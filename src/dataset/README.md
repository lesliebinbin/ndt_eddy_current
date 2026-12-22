# FER pulls

## LanceDB absolute channels (PyTorch Lightning)

Generate the private YAML manifest before training:

```sh
mise run fer_split --project "RFT trial" --seed 42 --output outputs/data.yml
```

`--db` defaults to `outputs/database/absolute`. Generation replaces the output file.
Entries are `[project, scan, pull label]`; file numbers follow sorted source paths
within a scan. The seed controls membership, independent of row order. The target
pull ratio is 3:1:1, keeping every `(project, scan, tube)` together. This evaluates
held-out tubes within scans, not transfer to an unseen inspection. The explicit
lists determine membership; changing only the YAML seed does not resplit.

```python
from dataset import FerDataModule

dm = FerDataModule(data_yaml='outputs/data.yml', batch_size=16)
dm.setup('fit')
train, valid, test = dm.train_dataloader(), dm.val_dataloader(), dm.test_dataloader()
```

For the three PyTorch datasets without Lightning use
`train_ds, valid_ds, test_ds = LanceFerDataset.from_yaml('outputs/data.yml')`.
The manifest selects one project. The three subsets share the same CPU cache.
Only training batches shuffle. Without a manifest, use the following for inspecting the full project:

```python
from dataset import FerDataModule

dm = FerDataModule('RFT trial', batch_size=16, num_workers=0)
dm.setup('predict')
batch = next(iter(dm.predict_dataloader()))
print(batch['x'].shape, batch['valid'].shape)
```

`LanceFerDataset('RFT trial')` reads `outputs/database/absolute` into CPU memory.
For another archive pass `path=...`. Full pulls become float32 `[8, L]` in
Abs1 40, Abs1 80, Abs2 40, Abs2 80 order, X then Y per channel. Batches have
`x [B, 8, T]`, `flags [B, T]`, `valid [B, T]`, `lengths [B]` and `metadata`.
Only padding is invalid. Keep flags separate from future MAE masks.

For fitting, `dm.setup('fit')` and `dm.train_dataloader()` shuffle full pulls.
By default all scans are used and validation is disabled. Set `val_scans=[...]`
to hold out entire named scans including repeat pulls. Prediction always reads
all scans in order. No cropping, scaling, windowing or reconstruction masking.
Workers use spawn; guard script entry points with `if __name__ == '__main__':`
when `num_workers > 0`. Use zero workers in interactive notebooks.

## Original six-channel HDF5 fixture

From the project root with the package installed (or `PYTHONPATH=src`):

```python
from dataset import FerDataset, collate_pulls
from torch.utils.data import DataLoader

dataset = FerDataset('data/trial/inspection.h5')
loader = DataLoader(dataset, batch_size=16, collate_fn=collate_pulls)
batch = next(iter(loader))
print(batch['x'].shape, batch['lengths'])
```

The dataset caches full recorded pulls on CPU. Each sample contains `x` [12, L]
in alternating X/Y order, `flags` [L], `length`, and acquisition metadata.
Counts are converted to float32 without scaling. Gates are inclusive and frames
outside them are retained. There are no targets.

Each batch contains `x` [B, 12, T], `flags` and `valid` [B, T], `lengths` [B],
and `metadata` (one dictionary per pull). T is the longest pull in that batch.
Only right padding has `valid=False`. A nonzero flag has no assigned defect
meaning. Group related pulls before splitting or creating windows.
