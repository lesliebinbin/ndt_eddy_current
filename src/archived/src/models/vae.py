"""Full-input patch VAE initialized from a symmetric-normalization MAE."""
import pytorch_lightning as pl
import torch
from einops import rearrange
from torch import nn
from torch.nn import functional as F

from fers.scaling import INT16_SCALE, normalize_int16, denormalize_int16
from .lightning_mae import LitMAE
from .mae import positions, transformer, increment_patches


class LitVAE(pl.LightningModule):
    @classmethod
    def from_mae(cls, path, **kwargs):
        if kwargs.get('tokenizer', 'patch') != 'patch':
            raise ValueError('MAE transfer currently supports patch tokens only')
        source = LitMAE.load_from_checkpoint(path, map_location='cpu', weights_only=True).model
        layer = source.encoder.layers[0]
        kwargs.setdefault('history_scale', source.history_scale)
        model = cls(channels=source.channels, patch_size=source.patch_size,
                    encoder_dim=source.embed.out_features, encoder_depth=len(source.encoder.layers),
                    heads=layer.self_attn.num_heads, source_checkpoint=str(path), **kwargs)
        model.embed.load_state_dict(source.embed.state_dict())
        model.encoder.load_state_dict(source.encoder.state_dict())
        if source.history_scale is not None:
            if model.hparams.history_scale != source.history_scale:
                raise ValueError('Incompatible MAE history scale')
            with torch.no_grad():
                model.diff_weight.copy_(source.diff_weight)
        return model

    def __init__(self, channels=8, patch_size=8, encoder_dim=128, encoder_depth=4, heads=4,
                 latent_dim=16, decoder_dim=64, decoder_depth=2, beta=1e-4, lr=.001,
                 encoder_lr_scale=.1, source_checkpoint=None, variational=True,
                 recon_loss="mse", huber_delta=.005, gradient_weight=0.,
                 weight_decay=0., decoder_type="transformer", kl_warmup_epochs=0,
                 deterministic_warmup_epochs=0, tokenizer="patch", history_scale=None):
        super().__init__()
        self.save_hyperparameters()
        if latent_dim < 1 or beta < 0 or encoder_lr_scale <= 0:
            raise ValueError('Invalid latent size, KL weight or encoder learning rate scale')
        if recon_loss not in ('mse', 'huber') or huber_delta <= 0 or gradient_weight < 0 or weight_decay < 0:
            raise ValueError('Invalid loss settings')
        if deterministic_warmup_epochs < 0 or (deterministic_warmup_epochs > 0 and not variational):
            raise ValueError('Deterministic warmup requires a nonnegative count and variational mode')
        if kl_warmup_epochs < 0 or (kl_warmup_epochs > 0 and not variational):
            raise ValueError('KL warmup requires a nonnegative epoch count and variational mode')
        if decoder_type not in ('transformer', 'conv'):
            raise ValueError('Expected transformer or conv decoder')
        if tokenizer not in ('patch', 'channel_patch', 'frequency_patch'):
            raise ValueError('Expected patch, channel_patch or frequency_patch tokenizer')
        if tokenizer in ('channel_patch', 'frequency_patch') and channels % 2:
            raise ValueError('Channel tokens require channels laid out as (measurement, X/Y)')
        if tokenizer == 'frequency_patch' and (channels // 2) % 2:
            raise ValueError('Frequency-patch tokens require an even number of coils')
        self.channels, self.patch_size, self.tokenizer = channels, patch_size, tokenizer
        if history_scale is not None:
            if tokenizer != 'patch' or history_scale <= 0:
                raise ValueError('History requires joint patches and positive scale')
            self.diff_weight = nn.Parameter(torch.zeros(encoder_dim, channels * patch_size))
        self.measurement_channels = channels // 2
        self.frequency_count = 2
        self.coils = self.measurement_channels // 2
        if tokenizer == 'channel_patch':
            self.embed = nn.Linear(2 * patch_size, encoder_dim)
            self.channel_embedding = nn.Embedding(self.measurement_channels, encoder_dim)
            nn.init.normal_(self.channel_embedding.weight, std=.02)
        elif tokenizer == 'frequency_patch':
            self.embed = nn.Linear(self.coils * 2 * patch_size, encoder_dim)
            self.frequency_embedding = nn.Embedding(self.frequency_count, encoder_dim)
            nn.init.normal_(self.frequency_embedding.weight, std=.02)
        else:
            self.embed = nn.Linear(channels * patch_size, encoder_dim)
        self.encoder = transformer(encoder_dim, heads, encoder_depth)
        self.variational = variational
        self.posterior = nn.Linear(encoder_dim, (2 if variational else 1) * latent_dim)
        self.project = nn.Linear(latent_dim, decoder_dim)
        if decoder_type == 'transformer':
            self.decoder = transformer(decoder_dim, heads, decoder_depth)
            self.head = nn.Linear(decoder_dim, channels * patch_size)
        else:
            p = patch_size
            levels = []
            while 2 ** len(levels) < p:
                levels.append(nn.Sequential(
                    nn.ConvTranspose1d(decoder_dim if not levels else decoder_dim // 2,
                                       decoder_dim // 2, 4, stride=2, padding=1),
                    nn.GELU(), nn.Conv1d(decoder_dim // 2, decoder_dim // 2, 3, padding=1)))
            if 2 ** len(levels) != p:
                raise ValueError('Conv decoder requires a power-of-two patch_size')
            self.decoder = nn.Sequential(*levels)
            self.head = nn.Conv1d(decoder_dim // 2, channels, 3, padding=1)

    def forward(self, batch):
        valid, p = batch['valid'], self.patch_size
        target = normalize_int16(batch['x'].float().masked_fill(~valid[:, None], 0))
        length = target.size(-1)
        pad = (0, -length % p)
        present = F.pad(valid, pad).unfold(1, p, p).any(-1)
        padded = F.pad(target, pad)
        if self.tokenizer == 'patch':
            patches = rearrange(padded, 'b c (n p) -> b n (p c)', p=p)
            tokens = self.embed(patches)
            if self.hparams.history_scale is not None:
                delta = increment_patches(target, valid, p, self.hparams.history_scale)
                tokens = tokens + F.linear(delta, self.diff_weight)
            features = self.encoder(tokens + positions(tokens), src_key_padding_mask=~present)
        elif self.tokenizer == 'channel_patch':
            b, n = present.shape
            m = self.measurement_channels
            patches = rearrange(padded, 'b (m g) (n p) -> b n m (g p)', m=m, p=p)
            tokens = self.embed(patches)
            tokens = tokens + self.channel_embedding.weight[None, None]
            tokens = tokens + positions(tokens[:, :, 0])[:, None, :]
            tokens = tokens.reshape(b, n * m, -1)
            padding = (~present).unsqueeze(-1).expand(-1, -1, m).reshape(b, n * m)
            features = self.encoder(tokens, src_key_padding_mask=padding)
            features = features.reshape(b, n, m, -1).mean(dim=2)
        else:
            b, n = present.shape
            f = self.frequency_count
            patches = rearrange(padded, 'b (coil f g) (n p) -> b n f (coil g p)',
                                coil=self.coils, f=f, p=p)
            tokens = self.embed(patches)
            tokens = tokens + self.frequency_embedding.weight[None, None]
            tokens = tokens + positions(tokens[:, :, 0])[:, None, :]
            tokens = tokens.reshape(b, n * f, -1)
            padding = (~present).unsqueeze(-1).expand(-1, -1, f).reshape(b, n * f)
            features = self.encoder(tokens, src_key_padding_mask=padding)
            features = features.reshape(b, n, f, -1).mean(dim=2)
        posterior = self.posterior(features).float()
        warm = (self.training and self.variational
                and self.current_epoch < self.hparams.deterministic_warmup_epochs)
        if self.variational:
            mu, logvar = posterior.chunk(2, dim=-1)
            logvar = logvar.clamp(-20, 10)
            z = mu if not self.training or warm else mu + torch.randn_like(mu) * (0.5 * logvar).exp()
            kl = .5 * (mu.square() + logvar.expm1() - logvar).sum(-1)
        else:
            mu = posterior
            z = mu
            kl = mu.new_zeros(mu.shape[:-1])
        decoded = self.project(z)
        if self.hparams.decoder_type == 'transformer':
            decoded = self.decoder(decoded + positions(decoded), src_key_padding_mask=~present)
            pred = rearrange(self.head(decoded), 'b n (p c) -> b c (n p)', p=p)[:, :, :length]
        else:
            decoded = decoded.transpose(1, 2)
            pred = self.head(self.decoder(decoded))[:, :, :length]
        error = (pred - target)
        mse = error.square().mean(1)[valid].mean()
        if self.hparams.recon_loss == 'mse':
            recon = mse
        else:
            recon = F.huber_loss(pred, target, reduction='none', delta=self.hparams.huber_delta).mean(1)[valid].mean()
        delta = self.hparams.huber_delta
        adjacent = valid[:, 1:] & valid[:, :-1]
        grad = (pred.diff(dim=-1) - target.diff(dim=-1)).abs()
        if self.hparams.recon_loss == 'huber':
            grad = torch.where(grad <= delta, .5 * grad.square() / delta, grad - .5 * delta)
        grad_loss = grad.mean(1)[adjacent].mean() if adjacent.any() else pred.sum() * 0
        mean_kl = kl[present].mean()
        kl_weight = self.hparams.beta
        if self.training and (warm or self.hparams.kl_warmup_epochs):
            if warm:
                kl_weight = 0.
            if self.hparams.kl_warmup_epochs:
                kl_weight *= min(1., (self.current_epoch + 1) / self.hparams.kl_warmup_epochs)
        loss = recon + self.hparams.gradient_weight * grad_loss + kl_weight * mean_kl
        return dict(loss=loss, recon=recon, gradient=grad_loss, mse=mse, kl=mean_kl,
                    patch_kl=kl.masked_fill(~present, 0), present=present,
                    mu=mu.masked_fill(~present[..., None], 0),
                    reconstruction=denormalize_int16(pred).masked_fill(~valid[:, None], 0))

    def _step(self, batch, stage):
        out = self(batch)
        metrics = {'loss': out['loss'], 'recon': out['recon'],
                   'gradient': out['gradient'],
                   'mse_raw': out['mse'] * INT16_SCALE**2, 'kl': out['kl']}
        for key, value in metrics.items():
            count = out['present'] if key == 'kl' else batch['valid']
            self.log(f'{stage}_{key}', value, on_epoch=True, on_step=False,
                     batch_size=int(count.sum()), sync_dist=True)
        return out['loss']

    def training_step(self, batch, batch_idx):
        return self._step(batch, 'train')

    def validation_step(self, batch, batch_idx):
        return self._step(batch, 'val')

    def test_step(self, batch, batch_idx):
        return self._step(batch, 'test')

    def configure_optimizers(self):
        lr = self.hparams.lr
        backbone = [*self.embed.parameters(), *self.encoder.parameters()]
        if self.hparams.history_scale is not None:
            backbone.append(self.diff_weight)
        if self.tokenizer == 'channel_patch':
            backbone += list(self.channel_embedding.parameters())
        elif self.tokenizer == 'frequency_patch':
            backbone += list(self.frequency_embedding.parameters())
        ids = {id(param) for param in backbone}
        return torch.optim.AdamW([
            {'params': backbone, 'lr': lr * self.hparams.encoder_lr_scale},
            {'params': [p for p in self.parameters() if id(p) not in ids]},
        ], lr=lr, weight_decay=self.hparams.weight_decay)
