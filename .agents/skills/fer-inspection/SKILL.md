---
name: fer-inspection
description: Read and verify the local Ferroscope 308 FER files, troubleshoot signal extraction, or prepare per-pull PyTorch inputs.
---

Run commands from the project root. Read `references/fer.md` for the supported format and limitations.

1. Establish the baseline with `uv run --no-project --with numpy --with h5py python scripts/check_data.py`. On mismatch check the manifest from `data/` with `sha256sum --quiet -c SHA256SUMS`. Keep the original fixtures intact.
2. For raw access use `from my_pytorch_extension.fer import read_fer` in the synced project, or set `PYTHONPATH=src` for lightweight uv runs. `labels, tubes, signals = read_fer(path)` returns channel names and two mappings keyed by integer record ID. Iterate signals for recorded pulls. Preserve the associated Tube fields.
3. For tensor work use the following pattern in a Torch environment. Copy the packed 25-byte records before passing them to Torch; their byte strides do not align with int16 elements.

```python
import torch

def as_tensor(frames):
    xy = torch.from_numpy(frames['pairs'].copy()).float()
    x = xy.flatten(1).T.contiguous()  # [12, L]
    flags = torch.from_numpy(frames['flag'].copy())
    return x, flags
```

4. Verify rear left record 11 has shape [12,538] and raw components [207,659] at `x[2:4,280]`. For HDF5, read `xy` and `flags` directly. Preserve lengths and distinguish padding from instrument flags. Use grouped splits before windowing and fit any normalization on training data only.
5. After reader edits rerun the baseline. Report unsupported layouts and any assumptions separately from verified results. Do not interpret sample flags as defect targets.
6. Follow `references/lancedb.md`. Run `mise run fer_to_lance_db --src <folder> --project <name> --output <directory>`; verify with `mise run fers db --verify --input <folder> --project <name> --output <directory>`. The scan identifier is the immediate parent folder. Preserve unrecorded entries and distinguish files by relative source plus record ID.
