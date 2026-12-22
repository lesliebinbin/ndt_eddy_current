# Deterministic autoencoder ablations

The original VAE checkpoint (`outputs/vae/version_0`) and transformer decoder
runs produced position-dependent eight-frame oscillations. Removing the
variational bottleneck alone did not fix them. A random encoder, 1D convolution
decoder, Huber reconstruction loss (delta 0.003 in normalized units), no
gradient penalty, no weight decay and 500 epochs reduced validation RMSE on
complete unflagged patches from 511 to 110 raw units (patch-mean baseline 96).
Its checkpoint is `outputs/ae/version_6/checkpoints/`; reproduce with:

```sh
mise run train --config configs/ae/random_conv_huber.yml --epochs 500
mise run fers vis --vae
```

The `version_0`-`version_5` and `version_7` directories are exploratory
ablations, not recommended models. Pretrained MAE initialization did not help
in the tested conv/Huber and conv/MSE runs. Variable-length padding remains
excluded; model input scaling is unchanged.

## Channel and frequency tokenizers

`channel_patch_conv_huber.yml` keeps the same deterministic Conv1D/Huber setup
but replaces the all-channel patch token with four channel-patch tokens per
time patch, a learned channel embedding and time positions. The four tokens are
mean-pooled into the same joint per-patch latent. `frequency_patch_conv_huber.yml`
uses two tokens per patch instead: one token for 40 Hz and one for 80 Hz, each
containing both coils, with a learned frequency embedding. Reproduce with:

```sh
mise run train --config configs/ae/channel_patch_conv_huber.yml
mise run train --config configs/ae/frequency_patch_conv_huber.yml
```

Validation comparison (same split, seed and 500-epoch budget; test not used):

| Run | Tokenizer | Encoder LR scale | Val Huber loss | Patch RMSE | Unflagged RMSE | All RMSE | Consecutive-diff RMSE |
|---|---|---:|---:|---:|---:|---:|---:|
| `version_6` | all-channel patch | 0.1 | **5.97e-6** | **109.94** | **268.52** | **506.45** | **235.33** |
| `version_9` | channel patch | 0.1 | 7.89e-6 | 161.09 | 366.81 | 579.56 | 289.85 |
| `version_10` | channel patch | 1.0 | 8.45e-6 | 154.63 | 429.71 | 695.75 | 273.29 |
| `version_11` | frequency patch | 0.1 | 8.56e-6 | 167.39 | 320.67 | 561.64 | 264.21 |

The explicit channel and frequency tokenizers did not improve reconstruction
in these runs; `version_6` remains the recommended AE. `version_9`-`version_11`
are kept as ViT-tokenization ablations. Metrics were computed with
`scripts/evaluate_reconstruction.py`; the held-out test split was not evaluated.
