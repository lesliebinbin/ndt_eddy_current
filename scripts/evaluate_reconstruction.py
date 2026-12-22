"""Evaluate a saved reconstruction checkpoint on one explicit split.

No labels are required. Padding is excluded; flagged frames are reported
separately from unflagged frames. The test split is never selected by default.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from dataset import FerDataModule  # noqa: E402
from fers.database import ROOT as DATABASE  # noqa: E402
from models.ae import LitAE  # noqa: E402


def evaluate(model, loader, device):
    model.eval()
    totals = {
        'frames': 0, 'flagged_frames': 0,
        'sq_all': 0., 'sq_unflagged': 0., 'sq_flagged': 0.,
        'patches': 0, 'patch_sq': 0., 'baseline_patch_sq': 0.,
        'adjacent': 0, 'diff_sq': 0., 'target_diff_sq': 0.,
        'in_gate_frames': 0, 'in_gate_flagged': 0,
        'in_gate_sq_all': 0., 'in_gate_sq_unflagged': 0., 'in_gate_sq_flagged': 0.,
        'in_gate_patches': 0, 'in_gate_patch_sq': 0., 'in_gate_baseline_patch_sq': 0.,
        'in_gate_adjacent': 0, 'in_gate_diff_sq': 0., 'in_gate_target_diff_sq': 0.,
        'pulls': len(loader.dataset),
    }
    mu_n = 0
    mu_dim_sum = mu_dim_sq = None

    with torch.inference_mode():
        for batch in loader:
            x = batch['x'].to(device)
            valid = batch['valid'].to(device)
            flags = batch['flags'].to(device)
            in_gate = batch['in_gate'].to(device) if 'in_gate' in batch else valid
            model_in = {'x': x, 'valid': valid, 'in_gate': in_gate, 'flags': flags}
            if 'nominal_xy' in batch:
                model_in['nominal_xy'] = batch['nominal_xy'].to(device)
            out = model(model_in)
            pred, target = out['reconstruction'], x
            err2 = (pred - target).square()
            b, c, t = err2.shape
            p = model.patch_size

            clean = valid & (flags == 0)
            flagged = valid & (flags != 0)
            totals['frames'] += int(valid.sum())
            totals['flagged_frames'] += int(flagged.sum())
            totals['sq_all'] += float((err2 * valid[:, None]).sum())
            totals['sq_unflagged'] += float((err2 * clean[:, None]).sum())
            totals['sq_flagged'] += float((err2 * flagged[:, None]).sum())

            ig_clean = in_gate & (flags == 0)
            ig_flagged = in_gate & (flags != 0)
            totals['in_gate_frames'] += int(in_gate.sum())
            totals['in_gate_flagged'] += int(ig_flagged.sum())
            totals['in_gate_sq_all'] += float((err2 * in_gate[:, None]).sum())
            totals['in_gate_sq_unflagged'] += float((err2 * ig_clean[:, None]).sum())
            totals['in_gate_sq_flagged'] += float((err2 * ig_flagged[:, None]).sum())

            # Consecutive-frame prediction error on unflagged adjacent frames.
            adjacent = (valid[:, 1:] & valid[:, :-1]
                        & (flags[:, 1:] == 0) & (flags[:, :-1] == 0))
            pred_diff = pred[:, :, 1:] - pred[:, :, :-1]
            target_diff = target[:, :, 1:] - target[:, :, :-1]
            diff_err = pred_diff - target_diff
            totals['adjacent'] += int(adjacent.sum())
            totals['diff_sq'] += float((diff_err.square() * adjacent[:, None]).sum())
            totals['target_diff_sq'] += float((target_diff.square() * adjacent[:, None]).sum())

            ig_adj = (in_gate[:, 1:] & in_gate[:, :-1]
                      & (flags[:, 1:] == 0) & (flags[:, :-1] == 0))
            totals['in_gate_adjacent'] += int(ig_adj.sum())
            totals['in_gate_diff_sq'] += float((diff_err.square() * ig_adj[:, None]).sum())
            totals['in_gate_target_diff_sq'] += float((target_diff.square() * ig_adj[:, None]).sum())

            # Complete unflagged patches: every frame valid and unflagged.
            pad = (-t) % p
            n = (t + pad) // p
            err2_pad = F.pad(err2, (0, pad)).view(b, c, n, p)
            patch_mse = err2_pad.mean(dim=(1, 3))
            target_pad = F.pad(target, (0, pad)).view(b, c, n, p)
            baseline_mse = (target_pad - target_pad.mean(dim=-1, keepdim=True)).square().mean(dim=(1, 3))

            complete = F.pad(clean.float(), (0, pad)).view(b, n, p).bool().all(-1)
            if complete.any():
                totals['patches'] += int(complete.sum())
                totals['patch_sq'] += float(patch_mse[complete].sum())
                totals['baseline_patch_sq'] += float(baseline_mse[complete].sum())

            ig_complete = F.pad(ig_clean.float(), (0, pad)).view(b, n, p).bool().all(-1)
            if ig_complete.any():
                totals['in_gate_patches'] += int(ig_complete.sum())
                totals['in_gate_patch_sq'] += float(patch_mse[ig_complete].sum())
                totals['in_gate_baseline_patch_sq'] += float(baseline_mse[ig_complete].sum())

            present = out['present']
            mu = out['mu'][present]
            if mu.numel():
                if mu_dim_sum is None:
                    mu_dim_sum = mu.new_zeros(mu.size(-1))
                    mu_dim_sq = mu.new_zeros(mu.size(-1))
                mu_dim_sum += mu.sum(0)
                mu_dim_sq += mu.square().sum(0)
                mu_n += mu.size(0)

    def rmse(sq, count):
        return (sq / count) ** .5 if count else float('nan')

    latent_std = ((mu_dim_sq / mu_n) - (mu_dim_sum / mu_n).square()).clamp_min_(0).sqrt() if mu_n else None
    result = {
        'checkpoint': model.hparams.get('source_checkpoint'),
        'tokenizer': model.hparams.get('tokenizer', 'patch'),
        'gate_only': bool(model.hparams.get('gate_only', False)),
        'mask_flagged': bool(model.hparams.get('mask_flagged', False)),
        'pulls': totals['pulls'],
        'frames': totals['frames'],
        'flagged_frame_fraction': totals['flagged_frames'] / totals['frames'],
        'rmse_all': rmse(totals['sq_all'], totals['frames'] * model.channels),
        'rmse_unflagged': rmse(totals['sq_unflagged'], (totals['frames'] - totals['flagged_frames']) * model.channels),
        'rmse_flagged': rmse(totals['sq_flagged'], totals['flagged_frames'] * model.channels),
        'flagged_squared_error_share': totals['sq_flagged'] / totals['sq_all'],
        'complete_unflagged_patches': totals['patches'],
        'patch_rmse': rmse(totals['patch_sq'], totals['patches']),
        'patch_mean_baseline_rmse': rmse(totals['baseline_patch_sq'], totals['patches']),
        'adjacent_unflagged_pairs': totals['adjacent'],
        'consecutive_diff_rmse': rmse(totals['diff_sq'], totals['adjacent'] * model.channels),
        'original_consecutive_diff_rmse': rmse(totals['target_diff_sq'], totals['adjacent'] * model.channels),
        'in_gate_frames': totals['in_gate_frames'],
        'in_gate_flagged_frames': totals['in_gate_flagged'],
        'in_gate_rmse_all': rmse(totals['in_gate_sq_all'], totals['in_gate_frames'] * model.channels),
        'in_gate_rmse_unflagged': rmse(totals['in_gate_sq_unflagged'], (totals['in_gate_frames'] - totals['in_gate_flagged']) * model.channels),
        'in_gate_rmse_flagged': rmse(totals['in_gate_sq_flagged'], totals['in_gate_flagged'] * model.channels),
        'in_gate_complete_unflagged_patches': totals['in_gate_patches'],
        'in_gate_patch_rmse': rmse(totals['in_gate_patch_sq'], totals['in_gate_patches']),
        'in_gate_patch_mean_baseline_rmse': rmse(totals['in_gate_baseline_patch_sq'], totals['in_gate_patches']),
        'in_gate_consecutive_diff_rmse': rmse(totals['in_gate_diff_sq'], totals['in_gate_adjacent'] * model.channels),
        'latent_std_mean': float(latent_std.mean()) if latent_std is not None else float('nan'),
        'latent_std_by_dim': latent_std.tolist() if latent_std is not None else [],
        'latent_active_dims': int((latent_std > .01).sum()) if latent_std is not None else 0,
    }
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--split', choices=('valid', 'test'), default='valid')
    parser.add_argument('--data-yaml', default='outputs/data.yml')
    parser.add_argument('--database', type=Path, default=DATABASE)
    parser.add_argument('--batch', type=int, default=16)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args(argv)
    if not args.checkpoint.is_file():
        parser.error('Checkpoint not found')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = LitAE.load_from_checkpoint(args.checkpoint, map_location='cpu', weights_only=True)
    model = model.to(device).eval()
    dm = FerDataModule(data_yaml=args.data_yaml, path=args.database, batch_size=args.batch)
    dm.setup('fit')
    loader = dm.val_dataloader() if args.split == 'valid' else dm.test_dataloader()
    result = evaluate(model, loader, device)
    result['checkpoint'] = str(args.checkpoint)
    result['split'] = args.split
    text = json.dumps(result, indent=2)
    print(text)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
