# Causal Transformer: why we added ΔX and ΔY

For joint next-frame prediction, adding **historical ΔX and ΔY with their own
scale and `asinh` compression** reduced validation mean absolute error (MAE)
from 48.26 to 35.69 raw counts on unflagged windows. This comparison keeps
the prediction target fixed. All four absolute channels share one frame token.

## Why the scale matters

LanceDB preserves signed `int16` measurements. At model input we divide X and Y
by 32,768, mapping the full instrument range to `[-1, 32767/32768]`. A typical
frame-to-frame change occupies only a small fraction of that range.

Across 101,002 within-pull transitions from the 202 training pulls, pooling
absolute differences over all eight components gave these percentiles:

| Percentile | Raw counts | After division by 32,768 |
|---|---:|---:|
| 50th | 12 | 0.000366 |
| 90th | 97 | 0.002960 |
| 99th | 613 | 0.018707 |
| 99.9th | 16,609 | 0.506866 |

We chose the training-set 90th percentile, **97 counts**, as a shared increment
scale. A 12-count change becomes 0.124 before compression. `asinh` preserves
sign, is nearly linear near zero and compresses large excursions. The small
scale of typical changes motivated this experiment; the results do not establish
why the original Transformer struggled to exploit them.

## One token per frame

Let `x[t]` contain the four X/Y pairs in dataset order. Version 7 adds two
features per channel: `ΔX[t] = X[t] − X[t−1]` and `ΔY[t] = Y[t] − Y[t−1]`.
The first frame of each pull uses zero increments because no history exists.

```text
input at t       = concat(x[t] / 32768, asinh((x[t] - x[t-1]) / 97))
training target  = (x[t+1] - x[t]) / 97
forecast in counts = x[t] + 97 * predicted_increment
```

The input projection maps 16 features to 128 dimensions. Causal attention
restricts each forecast to observations through frame `t`. Only the training
target uses the next measurement. The target has no `asinh` compression.
The Huber threshold remains 98.304 raw counts across the scale change.

## Validation evidence

Same seed (42), split and 100-epoch budget. Lower MAE is better. The comparison
uses 33,184 targets across 68 validation pulls, each with two prior frames.
The unflagged subset requires zero flags on both prior frames and the target
(31,928 windows). Training includes flagged measurements. Flags are not labels.

| Run | Historical features beyond X/Y | Target divisor | All MAE | Unflagged MAE |
|---|---|---:|---:|---:|
| Copy last frame | — | — | 121.25 | 48.10 |
| `version_0` | None | 32,768 | 121.99 | 48.73 |
| `version_6` | None | 97 | 121.42 | 48.26 |
| `version_7` | `asinh(ΔX/97)`, `asinh(ΔY/97)` | 97 | **109.30** | **35.69** |

Rescaling the target alone made little difference. Adding the transformed
historical increments reduced unflagged MAE by 26% relative to version 6.
Version 7 beat persistence on 64 of 68 pulls by MAE. Overall RMSE remained
close to persistence (1,127.59 vs 1,132.14). These are forecasting results;
defect detection remains unevaluated. The held-out test split was reserved.

## Follow-up: historical input ablations

All five runs predict increments divided by 97. The frequency variant uses
training P90 absolute increments pooled over both coils and X/Y per frequency
(129 for 40 Hz, 65 for 80 Hz). All four channels remain in one token.

| Version | History input | All MAE | Unflagged MAE | Unflagged MAE after sharp change | All RMSE |
|---|---|---:|---:|---:|---:|
| 6 | none | 121.42 | 48.26 | 276.00 | 1125.90 |
| 8 | Δ/32768 | 115.60 | 42.23 | 224.59 | 1122.59 |
| 9 | Δ/97 | 108.95 | 35.29 | 200.05 | 1128.42 |
| 7 | asinh(Δ/97) | 109.30 | 35.69 | 202.68 | 1127.59 |
| 10 | asinh(Δ/s_frequency) | 109.76 | 36.08 | 206.68 | 1127.69 |

Sharp means the preceding change's eight-component norm reached the training
95th percentile (564.24 counts). Version 9 beat persistence by MAE on 66/68 pulls.
Differences among versions 7, 9 and 10 need replication across seeds.

```sh
for variant in raw scaled frequency; do
  mise run train --config configs/causal/history_${variant}.yml
done
uv run python scripts/compare_increments.py outputs/causal/version_{6,8,9,7,10}/checkpoints/best-*.ckpt
```

## Transfer to reconstruction

`configs/{mae,ae,vae}/history.yml` add a zero-initialized linear projection of
asinh(Δ/97) to each joint patch embedding. Targets remain X/Y. Missing endpoint,
padding or a masked neighbor forces the corresponding difference to zero.
Both VAEs start with the original MAE version 0. MAE version 2 is a fresh control
matching the current initialization order. MAE and VAE ran 100 epochs, AE 500.

| Task | Control → history | All RMSE | Unflagged RMSE | Flagged RMSE |
|---|---|---:|---:|---:|
| MAE, 16,647 hidden frames (epoch-zero mask) | 2 → 1 | 2421.26 → 2447.97 | 1188.31 → 1428.50 | 11004.47 → 10407.76 |
| AE, full input | 6 → 12 | 506.45 → 484.37 | 268.52 → 273.82 | 2419.02 → 2253.64 |
| VAE, posterior mean | 0 → 4 | 1395.92 → 1367.78 | 800.58 → 815.07 | 6452.15 → 6203.40 |

Compare within each row. Unflagged here refers to the target frame alone.
On complete unflagged patches AE RMSE rose from 109.94 to 150.20 and VAE
from 511.33 to 518.38. Retain the original reconstruction baselines.
See `outputs/mae/history_metrics.txt`, `outputs/history_reconstruction.txt`
and `outputs/causal/history_comparison.txt`. All comparisons use validation only.

Implementation: [causal.py](../src/models/causal.py). Configs: [target scaling](../configs/causal/increment.yml)
and [historical increments](../configs/causal/increment_history.yml).
Saved comparison: `outputs/causal/increment_comparison.txt`. Recompute from the project root:

```sh
uv run python scripts/compare_increments.py outputs/causal/version_{0,6,7}/checkpoints/best-*.ckpt
```
