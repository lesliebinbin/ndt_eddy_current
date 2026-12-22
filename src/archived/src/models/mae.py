"""Temporal masked autoencoder. One patch covers all components of adjacent frames."""
import hashlib
import json
import math

import torch
from einops import rearrange, repeat
from torch import nn
from torch.nn import functional as F


from fers.scaling import denormalize_int16, normalize_int16


def patch_mask(lengths, num_patches, ratio, seed, epoch, keys):
    """Sample on CPU so padding, device, batch order and worker count do not affect masks."""
    if len(keys) != len(lengths):
        raise ValueError('Expected one stable identifier per pull')
    mask = torch.zeros(len(keys), num_patches, dtype=torch.bool)
    for row, (key, count) in enumerate(zip(keys, lengths)):
        if count < 2:
            raise ValueError('Each pull needs at least two patches; reduce patch_size')
        payload = json.dumps([seed, epoch, key], separators=(',', ':')).encode()
        local_seed = int.from_bytes(hashlib.sha256(payload).digest()[:8], 'big')
        rng = torch.Generator().manual_seed(local_seed)
        hidden = max(1, min(count - 1, round(count * ratio)))
        mask[row, torch.randperm(count, generator=rng)[:hidden]] = True
    return mask


def positions(tokens):
    length, width = tokens.shape[1:]
    steps = torch.arange(length, device=tokens.device, dtype=torch.float32)
    frequencies = torch.arange(0, width, 2, device=tokens.device) / width
    angles = steps[:, None] * torch.exp(-math.log(10000) * frequencies)
    return torch.cat((angles.sin(), angles.cos()), dim=-1)[:, :width].to(tokens.dtype)


def transformer(width, heads, depth):
    layer = nn.TransformerEncoderLayer(width, heads, dim_feedforward=4 * width,
                                       dropout=0., activation='gelu', batch_first=True, norm_first=True)
    stack = nn.TransformerEncoder(layer, depth, norm=nn.LayerNorm(width), enable_nested_tensor=False)
    # TransformerEncoder clones the initial layer, so initialize matrices independently.
    for param in stack.parameters():
        if param.ndim > 1:
            nn.init.xavier_uniform_(param)
    return stack


def increment_patches(target, observed, p, scale):
    """Normalized [B,C,T] input. Both endpoints must be observable."""
    pairs = observed[:, 1:] & observed[:, :-1]
    delta = target.diff(dim=-1).masked_fill(~pairs[:, None], 0)
    delta = F.pad(delta, (1, -target.size(-1) % p))
    return rearrange((delta * (32768 / scale)).asinh(), 'b c (n p) -> b n (p c)', p=p)


class SignalMAE(nn.Module):
    def __init__(self, channels=8, patch_size=8, mask_ratio=0.5, mask_seed=42,
                 encoder_dim=128, encoder_depth=4, decoder_dim=64, decoder_depth=2, heads=4,
                 tokenizer='patch', history_scale=None):
        super().__init__()
        if patch_size < 1 or not 0 < mask_ratio < 1:
            raise ValueError('Expected positive patch_size and 0 < mask_ratio < 1')
        if tokenizer not in ('patch', 'channel_patch', 'frequency_patch'):
            raise ValueError('Expected patch, channel_patch or frequency_patch tokenizer')
        if tokenizer in ('channel_patch', 'frequency_patch') and channels % 2:
            raise ValueError('Channel tokens require channels laid out as (measurement, X/Y)')
        if tokenizer == 'frequency_patch' and (channels // 2) % 2:
            raise ValueError('Frequency-patch tokens require an even number of coils')
        self.channels, self.patch_size, self.tokenizer = channels, patch_size, tokenizer
        self.history_scale = history_scale
        if history_scale is not None:
            if tokenizer != 'patch' or history_scale <= 0:
                raise ValueError('History requires joint patches and positive scale')
            self.diff_weight = nn.Parameter(torch.zeros(encoder_dim, channels * patch_size))
        self.measurement_channels = channels // 2
        self.frequency_count = 2
        self.coils = self.measurement_channels // 2
        self.mask_ratio, self.mask_seed = mask_ratio, mask_seed
        if tokenizer == 'channel_patch':
            self.embed = nn.Linear(2 * patch_size, encoder_dim)
            self.channel_embedding = nn.Embedding(self.measurement_channels, encoder_dim)
            nn.init.normal_(self.channel_embedding.weight, std=.02)
            self.decoder_channel_embedding = nn.Embedding(self.measurement_channels, decoder_dim)
            nn.init.normal_(self.decoder_channel_embedding.weight, std=.02)
            self.head = nn.Linear(decoder_dim, 2 * patch_size)
        elif tokenizer == 'frequency_patch':
            token_values = self.coils * 2 * patch_size
            self.embed = nn.Linear(token_values, encoder_dim)
            self.frequency_embedding = nn.Embedding(self.frequency_count, encoder_dim)
            nn.init.normal_(self.frequency_embedding.weight, std=.02)
            self.decoder_frequency_embedding = nn.Embedding(self.frequency_count, decoder_dim)
            nn.init.normal_(self.decoder_frequency_embedding.weight, std=.02)
            self.head = nn.Linear(decoder_dim, token_values)
        else:
            self.embed = nn.Linear(channels * patch_size, encoder_dim)
            self.head = nn.Linear(decoder_dim, channels * patch_size)
        self.encoder = transformer(encoder_dim, heads, encoder_depth)
        self.project = nn.Linear(encoder_dim, decoder_dim)
        self.mask_token = nn.Parameter(torch.randn(decoder_dim) * 0.02)
        self.decoder = transformer(decoder_dim, heads, decoder_depth)

    def forward(self, x, valid, keys, *, epoch=0):
        """x: [B,C,T], valid: right-padded [B,T], keys: stable pull IDs."""
        b, c, t = x.shape
        if c != self.channels or valid.shape != (b, t) or valid.dtype != torch.bool:
            raise ValueError('Unexpected channel count or validity mask')
        lengths = valid.sum(1)
        if not torch.equal(valid, torch.arange(t, device=x.device) < lengths[:, None]):
            raise ValueError('Expected right padding only')
        p = self.patch_size
        counts = ((lengths + p - 1) // p).tolist()
        n = (t + p - 1) // p
        hidden = patch_mask(counts, n, self.mask_ratio, self.mask_seed, epoch, keys).to(x.device)
        present = rearrange(F.pad(valid, (0, n*p-t)), 'b (n p) -> b n p', p=p).any(-1)
        visible = present & ~hidden
        clean = x.float().masked_fill(~valid[:, None], 0)
        target = normalize_int16(clean)
        padded = F.pad(target, (0, n*p-t))
        rows, cols = visible.nonzero(as_tuple=True)
        slots = visible.long().cumsum(1)[rows, cols] - 1
        sizes = visible.sum(1)
        width = int(sizes.max())
        if self.tokenizer == 'patch':
            patches = rearrange(padded, 'b c (n p) -> b n (p c)', p=p)
            tokens = self.embed(patches)
            if self.history_scale is not None:
                observed = visible.repeat_interleave(p, dim=1)[:, :t] & valid
                tokens = tokens + F.linear(increment_patches(target, observed, p, self.history_scale), self.diff_weight)
            tokens = tokens + positions(tokens)

            # Pack visible tokens, retaining their original positions for decoding.
            packed = tokens.new_zeros(b, width, tokens.size(-1))
            packed[rows, slots] = tokens[rows, cols]
            padding = torch.arange(width, device=x.device) >= sizes[:, None]
            encoded = self.encoder(packed, src_key_padding_mask=padding)
            decoded = self.mask_token.to(encoded.dtype).expand(b, n, -1).clone()
            decoded[rows, cols] = self.project(encoded[rows, slots]).to(decoded.dtype)
            decoded = self.decoder(decoded + positions(decoded), src_key_padding_mask=~present)
            pred = rearrange(self.head(decoded), 'b n (p c) -> b c (n p)', p=p)[:, :, :t]
        elif self.tokenizer == 'channel_patch':
            m = self.measurement_channels
            patches = rearrange(padded, 'b (m g) (n p) -> b n m (g p)', m=m, p=p)
            tokens = self.embed(patches)
            tokens = tokens + self.channel_embedding.weight[None, None]
            tokens = tokens + positions(tokens[:, :, 0])[:, None, :]

            packed = tokens.new_zeros(b, width, m, tokens.size(-1))
            packed[rows, slots] = tokens[rows, cols]
            packed = packed.reshape(b, width * m, -1)
            patch_padding = torch.arange(width, device=x.device) >= sizes[:, None]
            padding = patch_padding[:, :, None].expand(-1, -1, m).reshape(b, width * m)
            encoded = self.encoder(packed, src_key_padding_mask=padding)
            encoded = encoded.reshape(b, width, m, -1)
            decoded = self.mask_token.to(encoded.dtype).expand(b, n, m, -1).clone()
            decoded[rows, cols] = self.project(encoded[rows, slots]).to(decoded.dtype)
            decoded = decoded + self.decoder_channel_embedding.weight[None, None]
            decoded = decoded + positions(decoded[:, :, 0])[:, None, :]
            decoded = decoded.reshape(b, n * m, -1)
            token_padding = (~present).unsqueeze(-1).expand(-1, -1, m).reshape(b, n * m)
            decoded = self.decoder(decoded, src_key_padding_mask=token_padding)
            pred = rearrange(self.head(decoded), 'b (n m) (g p) -> b (m g) (n p)', m=m, p=p)[:, :, :t]
        else:
            f = self.frequency_count
            patches = rearrange(padded, 'b (coil f g) (n p) -> b n f (coil g p)',
                                coil=self.coils, f=f, p=p)
            tokens = self.embed(patches)
            tokens = tokens + self.frequency_embedding.weight[None, None]
            tokens = tokens + positions(tokens[:, :, 0])[:, None, :]

            packed = tokens.new_zeros(b, width, f, tokens.size(-1))
            packed[rows, slots] = tokens[rows, cols]
            packed = packed.reshape(b, width * f, -1)
            patch_padding = torch.arange(width, device=x.device) >= sizes[:, None]
            padding = patch_padding[:, :, None].expand(-1, -1, f).reshape(b, width * f)
            encoded = self.encoder(packed, src_key_padding_mask=padding)
            encoded = encoded.reshape(b, width, f, -1)
            decoded = self.mask_token.to(encoded.dtype).expand(b, n, f, -1).clone()
            decoded[rows, cols] = self.project(encoded[rows, slots]).to(decoded.dtype)
            decoded = decoded + self.decoder_frequency_embedding.weight[None, None]
            decoded = decoded + positions(decoded[:, :, 0])[:, None, :]
            decoded = decoded.reshape(b, n * f, -1)
            token_padding = (~present).unsqueeze(-1).expand(-1, -1, f).reshape(b, n * f)
            decoded = self.decoder(decoded, src_key_padding_mask=token_padding)
            pred = rearrange(self.head(decoded), 'b (n f) (coil g p) -> b (coil f g) (n p)',
                             f=f, coil=self.coils, p=p)[:, :, :t]
        mask = repeat(hidden, 'b n -> b (n p)', p=p)[:, :t] & valid
        error = (pred.float() - target).square().mean(dim=1)
        pred = denormalize_int16(pred).masked_fill(~valid[:, None], 0)
        return {'loss': error[mask].mean(), 'prediction': pred, 'mask': mask,
                'patch_mask': hidden, 'reconstruction': torch.where(mask[:, None], pred, clean)}
