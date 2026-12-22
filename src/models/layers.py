import math
import torch
from torch import nn
from torch.nn import functional as F
from einops import rearrange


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


