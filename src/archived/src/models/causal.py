"""Joint one-frame-ahead prediction, with observed history at every step."""
import pytorch_lightning as pl
import torch
from torch import nn
from torch.nn import functional as F

from .mae import transformer, positions


class LitCausal(pl.LightningModule):
    channels = 8

    def __init__(self, width=128, heads=4, depth=4, delta=.003, lr=.001, horizon=1, residual=True,
                 increment_scale=None, history_diff=False, history_scale=None, compress=True):
        super().__init__()
        if horizon < 1:
            raise ValueError('Positive horizon required')
        if increment_scale is not None and (increment_scale <= 0 or not residual):
            raise ValueError('Scaled increments require positive scale and residual prediction')
        if history_diff and increment_scale is None:
            raise ValueError('History differences require increment_scale')
        if history_scale is not None:
            scales = torch.as_tensor(history_scale)
            if not history_diff or scales.shape not in ((), (8,)) or not (scales > 0).all():
                raise ValueError('Expected positive scalar or eight history scales')
        self.save_hyperparameters()
        self.embed = nn.Linear(16 if history_diff else 8, width)
        self.blocks = transformer(width, heads, depth)
        self.head = nn.Linear(width, 8)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, batch):
        valid = batch['valid']
        x = batch['x'].float().transpose(1, 2).masked_fill(~valid[..., None], 0) / 32768
        k = self.hparams.horizon
        past = x[:, :-k]
        scale = self.hparams.increment_scale
        inputs = past
        if self.hparams.history_diff:
            divisor = self.hparams.history_scale
            ratio = 32768 / scale if divisor is None else 32768 / past.new_tensor(divisor)
            diff = past.diff(dim=1, prepend=past[:, :1]) * ratio
            inputs = torch.cat((past, diff.asinh() if self.hparams.compress else diff), dim=-1)
        h = self.embed(inputs)
        mask = torch.ones(h.size(1), h.size(1), device=h.device, dtype=torch.bool).triu(1)
        # Right padding is always in the future of every scored query.
        h = self.blocks(h + positions(h), mask=mask, is_causal=True)
        pred = self.head(h)
        pairs = valid[:, :-k] & valid[:, k:]
        if scale is not None:
            ratio = 32768 / scale
            target = (x[:, k:] - past) * ratio
            loss = F.huber_loss(pred[pairs], target[pairs], delta=self.hparams.delta * ratio)
            pred = past + pred / ratio
        else:
            if self.hparams.residual:
                pred = past + pred
            loss = F.huber_loss(pred[pairs], x[:, k:][pairs], delta=self.hparams.delta)
        return dict(loss=loss, valid=pairs, prediction=pred.masked_fill(~pairs[..., None], 0)*32768)

    def _step(self, batch, stage):
        out = self(batch)
        self.log(stage + '_loss', out['loss'], batch_size=int(out['valid'].sum()),
                 on_step=False, on_epoch=True, sync_dist=True)
        return out['loss']

    def training_step(self, batch, batch_idx):
        return self._step(batch, 'train')

    def validation_step(self, batch, batch_idx):
        return self._step(batch, 'val')

    def configure_optimizers(self):
        return torch.optim.AdamW(self.parameters(), lr=self.hparams.lr, weight_decay=0.)
