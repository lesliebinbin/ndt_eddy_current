"""Lightning entry point for FER MAE and VAE training."""
import argparse
import math
from pathlib import Path

import pytorch_lightning as pl
import torch
import yaml
from pytorch_lightning.callbacks import ModelCheckpoint
from pytorch_lightning.loggers import CSVLogger

from dataset import FerDataModule
from fers.database import ROOT
from .lightning_mae import LitMAE
from .vae import LitVAE
from .causal import LitCausal


def gpu_ids(value):
    try:
        ids = [int(part) for part in value.split(',')]
    except ValueError as exc:
        raise argparse.ArgumentTypeError('Use comma-separated GPU indices') from exc
    if min(ids) < 0 or len(set(ids)) != len(ids):
        raise argparse.ArgumentTypeError('GPU indices must be distinct and nonnegative')
    return ids


def read_yaml(path):
    mapping = yaml.safe_load(Path(path).read_text(encoding='utf-8'))
    if not isinstance(mapping, dict):
        raise ValueError('Expected a YAML mapping')
    return mapping


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--batch', type=int, default=16, help='Pulls per GPU')
    parser.add_argument('--epochs', type=int, help='Override max_epochs from YAML')
    parser.add_argument('--gpus', type=gpu_ids, default='0,1')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args(argv)
    if args.batch < 1 or not math.isfinite(args.lr) or args.lr <= 0:
        parser.error('Batch size and learning rate must be positive')
    if max(args.gpus) >= torch.cuda.device_count():
        parser.error('Requested GPU unavailable; check --gpus and CUDA_VISIBLE_DEVICES')

    config = read_yaml(args.config)
    kind = config.pop('kind', 'mae')
    if kind not in ('mae', 'vae', 'ae', 'causal'):
        parser.error('Unknown model kind')
    pretrained = config.pop('pretrained', None)
    if pretrained and not Path(pretrained).is_file():
        parser.error('Pretrained checkpoint does not exist')
    seed = config.pop('seed', 42)
    epochs = config.pop('max_epochs', 50)
    if args.epochs is not None:
        epochs = args.epochs
    workers = config.pop('num_workers', 0)
    if not isinstance(epochs, int) or epochs < 1 or not isinstance(workers, int) or workers < 0:
        parser.error('Expected positive max_epochs and nonnegative num_workers')
    pl.seed_everything(seed, workers=True)
    dm = FerDataModule(data_yaml=config.pop('data_yaml', 'outputs/data.yml'),
                       path=config.pop('database', ROOT), batch_size=args.batch,
                       num_workers=workers, pin_memory=True)
    # Accept either a training config referencing a model file or a flat model YAML.
    if 'model' in config:
        model_config = read_yaml(config.pop('model'))
        if config:
            parser.error('Unexpected training keys: ' + ', '.join(config))
    else:
        model_config = config
    model_config['lr'] = args.lr
    if kind == 'causal':
        model = network = LitCausal(**model_config)
    elif kind == 'mae':
        model = LitMAE(**model_config)
        network = model.model
    else:
        model_config.setdefault('variational', kind == 'vae')
        if pretrained:
            model = LitVAE.from_mae(pretrained, **model_config)
        else:
            model = LitVAE(**model_config)
        network = model
    dm.setup('fit')
    for subset in (dm.train_set, dm.val_set):
        for index in subset.indices:
            sample = dm.dataset.samples[index]
            minimum = network.patch_size if kind == 'mae' else model.hparams.get('horizon', 0)
            if sample['length'] <= minimum or sample['x'].size(0) != network.channels:
                parser.error('Check patch size and channel count against the dataset')
    strategy = 'ddp' if len(args.gpus) > 1 else 'auto'
    print(f'GPUs={args.gpus} strategy={strategy} lr={args.lr} batch/GPU={args.batch} '
          f'global batch={args.batch * len(args.gpus)} epochs={epochs} '
          f'train={len(dm.train_set)} valid={len(dm.val_set)} test={len(dm.test_set)}')
    if args.dry_run:
        model.eval()
        with torch.inference_mode():
            batch = next(iter(dm.val_dataloader()))
            if not torch.isfinite(model(batch)['loss']):
                raise ValueError('Nonfinite validation forward pass')
        print('Dry run passed. No training or checkpoint writes.')
        return

    checkpoint = ModelCheckpoint(monitor='val_loss', mode='min', save_top_k=1,
                                 save_last=True, filename='best-{epoch:03d}-{val_loss:.5f}')
    trainer = pl.Trainer(accelerator='gpu', devices=args.gpus, strategy=strategy,
                         max_epochs=epochs, default_root_dir='outputs', log_every_n_steps=1,
                         logger=CSVLogger('outputs', name=kind), callbacks=[checkpoint])
    trainer.fit(model, datamodule=dm)


if __name__ == '__main__':
    main()
