import pytorch_lightning as pl
from torch.optim import AdamW

from fers.scaling import INT16_SCALE
from .mae import SignalMAE


class LitMAE(pl.LightningModule):
    """FER Lightning adapter. Evaluation uses a fixed mask per recording."""

    def __init__(self, lr=0.001, **model_kwargs):
        super().__init__()
        self.save_hyperparameters()
        self.model = SignalMAE(**model_kwargs)

    def forward(self, batch, *, epoch=0):
        keys = [(m['project'], m['scan'], m['source'], m['record_id']) for m in batch['metadata']]
        return self.model(batch['x'], batch['valid'], keys, epoch=epoch)

    def _step(self, batch, stage):
        result = self(batch, epoch=self.current_epoch if stage == 'train' else 0)
        self.log_dict({f'{stage}_loss': result['loss'],
                       f'{stage}_mse_raw': result['loss'].detach() * INT16_SCALE**2},
                      on_epoch=True, on_step=False, batch_size=int(result['mask'].sum()), sync_dist=True)
        return result['loss']

    def training_step(self, batch, batch_idx):
        return self._step(batch, 'train')

    def validation_step(self, batch, batch_idx):
        return self._step(batch, 'val')

    def test_step(self, batch, batch_idx):
        return self._step(batch, 'test')

    def configure_optimizers(self):
        return AdamW(self.parameters(), lr=self.hparams.lr)
