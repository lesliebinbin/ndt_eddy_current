# FER masked autoencoder

For next-frame forecasting, see [Causal Transformer: ΔX/ΔY features, normalization and validation results](../../references/causal-increments.md).

## Training

From the project root, check the split, visible GPU indices and one CPU validation
forward pass without training:

```sh
mise run train --config configs/mae/train.yml --dry-run
```

Start training explicitly with:

```sh
mise run train --config configs/mae/train.yml --lr 0.001 --batch 16 --gpus 0,1
```

Use `--epochs 100` to override `max_epochs` for one run. Batch size is per device (32 total for two
GPUs). Use `--gpus 0` for one device. Multiple devices use Lightning DDP.
`configs/mae/train.yml` selects the model YAML, database, split manifest, training
seed, workers and epoch limit. A flat model YAML also works with training defaults.
The CLI controls the learning rate. The split and mask seeds are independent.
CSV metrics and best-validation and last checkpoints go under
`outputs/mae/version_*/`. Fitting never evaluates the held-out test split.

## Tokenizers

`LitVAE` and `SignalMAE` support three tokenizers. The default `patch` tokenizer
flattens all eight components of an eight-frame patch into one token. The
`channel_patch` tokenizer treats each measurement channel (four absolute
channels, each with X/Y) as a separate temporal-patch token. The
`frequency_patch` tokenizer instead uses one token per excitation frequency,
each containing both coils over the time patch. Both explicit tokenizers add a
learned channel or frequency embedding and time positions, and let transformer
attention mix the resulting tokens. For MAE, masking still hides all tokens of
a patch together. For `LitVAE`, the tokens of one patch are mean-pooled before
the joint per-patch latent; its decoder is unchanged. Existing patch-token
checkpoints keep their original state dict and load with the default tokenizer.

Note that `LitVAE` is the shared Lightning autoencoder class: deterministic AE
runs use `variational: false` and `beta: 0`, so they have no sampling or KL
term. The encoder is a transformer over the selected tokens; the best
deterministic runs use a Conv1D decoder.

Reconstruction checkpoints can be evaluated on the validation split with:

```sh
uv run python scripts/evaluate_reconstruction.py \
  --checkpoint outputs/ae/version_6/checkpoints/best-*.ckpt \
  --output outputs/ae/version_6/validation_metrics.json
```

The script reports all-frame, unflagged and flagged RMSE, complete unflagged
patch RMSE, the patch-mean baseline and consecutive-frame difference error.

## Mask preview

Run `mise run fers vis --mae` to preview the masks for a project, scan and pull.
Choose a trusted `outputs/mae/<run>/checkpoints/*.ckpt` trained with symmetric
scaling to overlay CPU predictions on hidden frames. Older scaling conventions
cannot be inferred from checkpoint names. Seed, ratio and patch size follow the
checkpoint; epoch controls the mask only. The plot uses normalized values; RMSE
and mean absolute error use raw units for the selected component on hidden frames.
Flags and sample gates are displayed without filtering. Clear the checkpoint for
mask-only mode. All viewers default to Validation and also offer Test for final evaluation.
Select X or Y to inspect the original trace and visible input with synchronized axes.
The mask strip and patch table include the final partial patch. Seed, epoch, patch
size and ratio are interactive; changes do not edit the baseline or train a model.

Forward-only example from the project root:

```python
from pathlib import Path
import torch
import yaml
from dataset import FerDataModule
from models.lightning_mae import LitMAE

dm = FerDataModule(data_yaml='outputs/data.yml', batch_size=4)
dm.setup('fit')
batch = next(iter(dm.val_dataloader()))
config = yaml.safe_load(Path('configs/mae/baseline.yaml').read_text())
model = LitMAE(**config).eval()
with torch.inference_mode():
    result = model(batch)
print(result['prediction'].shape, result['mask'].shape)
```

Each sample is a full pull `[8,T]`. The encoder receives visible temporal patches only.
All eight components share the same hidden frames. A partial final patch is zero-padded;
padding never contributes to loss. At least two patches are needed. The model maps
inputs and targets to `[-1, 32767/32768]` via `x.float() / 32768` and keeps padding zero.
Pass raw counts to the model. `prediction` and `reconstruction` return raw units,
without clipping. `*_loss` is normalized masked MSE; `*_mse_raw` is that loss times
`32768²`. No gate filtering or flag exclusion is applied. Extreme counts may still
dominate squared error. Older raw or `[0,1]` checkpoints require their original scaling code.

The local CPU random generator uses the mask seed, epoch, project, scan, source and
record ID. Training uses the current epoch. Validation, test and ordinary forward calls
default to epoch zero. Pass `epoch=...` to preview other masks. This controls mask
selection independently of weight initialization, split seed and DataLoader shuffle.

`mask` is `[B,T]` true only for hidden valid frames. `patch_mask` is `[B,N]`.
`prediction` is the decoder output; `reconstruction` copies visible inputs and fills
hidden frames with predictions. Both are `[B,8,T]`. Only masked positions are scored.
The model starts with random weights. Reconstruction error is not a defect label.
