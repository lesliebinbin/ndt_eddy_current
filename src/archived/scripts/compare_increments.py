"""Aggregate one-step validation errors in raw counts; no pull identifiers."""
from pathlib import Path
import sys

import torch
from dataset import FerDataModule
from models.causal import LitCausal


@torch.inference_mode()
def main(paths):
    dm = FerDataModule(data_yaml='outputs/data.yml', path='outputs/database/absolute')
    dm.setup('fit')
    train = torch.cat([s['x'].diff().T for s in dm.train_set])
    cutoff = train.norm(dim=1).quantile(.95)
    scale = train.abs().flatten().quantile(.9)
    print('Train increment scale and sharp cutoff:', scale.item(), cutoff.item())
    models = [LitCausal.load_from_checkpoint(p, map_location='cpu', weights_only=True).eval() for p in paths]
    assert all(m.hparams.horizon == 1 and m.hparams.increment_scale in (None, scale.item()) for m in models)
    names = ['copy', 'linear'] + [Path(p).parent.parent.name for p in paths]
    errors, changes, flags, pull_mae = [], [], [], []
    for batch in dm.val_dataloader():
        x = batch['x'].transpose(1, 2)
        prev = x[:, 1:-1]
        slope = prev - x[:, :-2]
        valid = batch['valid'][:, 2:]
        preds = [prev, prev+slope] + [m(batch)['prediction'][:, 1:] for m in models]
        err = torch.stack(preds) - x[:, 2:]
        errors.append(err[:, valid])
        changes.append(slope[valid].norm(dim=1))
        flags.append(batch['flags'].unfold(1, 3, 1).bool().any(-1)[valid])
        pull_mae.extend(row[:, mask].abs().mean((1,2)) for row, mask in zip(err.transpose(0,1), valid) if mask.any())
    e = torch.cat(errors, 1).double()
    sharp = torch.cat(changes) >= cutoff
    flagged = torch.cat(flags)
    pulls = torch.stack(pull_mae)
    print('Models:', names, 'pulls beating copy by MAE:', (pulls < pulls[:, :1]).sum(0).tolist())
    for label, mask in [('all', sharp | ~sharp), ('after sharp', sharp), ('remaining', ~sharp),
                        ('unflagged', ~flagged), ('flagged window', flagged), ('sharp unflagged', sharp & ~flagged)]:
        print(label, int(mask.sum()), 'MAE RMSE mean absolute predicted change')
        for name, err in zip(names, e):
            v = err[mask]
            print(name, '%.3f %.3f %.3f' % (v.abs().mean(), v.square().mean().sqrt(), (v-e[0, mask]).abs().mean()))


if __name__ == '__main__':
    main(sys.argv[1:])
