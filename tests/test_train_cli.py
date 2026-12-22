from unittest.mock import patch

import pytest

from models import train


@pytest.mark.parametrize('extra,devices,strategy,batch,lr', [
    ([], [0, 1], 'ddp', 16, .001),
    (['--gpus', '1', '--batch', '4', '--lr', '.0002'], [1], 'auto', 4, .0002),
])
def test_train_wiring(extra, devices, strategy, batch, lr):
    with patch.object(train.pl, 'Trainer') as trainer, patch.object(train, 'FerDataModule') as data, \
            patch.object(train.torch.cuda, 'device_count', return_value=2):
        train.main(['--config', 'configs/ae/random_conv_huber.yml', *extra])
        assert trainer.call_args.kwargs['devices'] == devices
        assert trainer.call_args.kwargs['strategy'] == strategy
        assert data.call_args.kwargs['batch_size'] == batch
        fit = trainer.return_value.fit
        assert fit.call_args.args[0].hparams.lr == lr
        assert fit.call_args.kwargs['datamodule'] is data.return_value
        trainer.return_value.test.assert_not_called()
