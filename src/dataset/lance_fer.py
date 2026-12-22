"""CPU datasets and Lightning loaders for absolute-channel FER archives."""
from pathlib import Path

import lancedb
import pytorch_lightning as pl
import torch
from einops import rearrange
from torch.utils.data import DataLoader, Dataset, Subset

from fers.database import ROOT, display_name, namespace_id, labeled_rows
from .fer import collate_pulls


CHANNELS = ('Abs1 40 Hz', 'Abs1 80 Hz', 'Abs2 40 Hz', 'Abs2 80 Hz')
ALL_CHANNELS = ('Abs1 40 Hz', 'Abs1 80 Hz', 'Abs2 40 Hz', 'Abs2 80 Hz',
                'Diff A1_A2 40 Hz', 'Diff A1_A2 80 Hz')


class LanceFerDataset(Dataset):
    """Cache one project's recorded pulls without sharing DB handles with workers.

    Supports both legacy 4-channel absolute archives (`outputs/database/absolute`)
    and v2 multi-channel archives (`outputs/database/rft_v2`, including Diff and
    provenance/calibration metadata). Pass `channels=...` to select a specific
    ordered channel subset.
    """

    def __init__(self, project: str, path: str | Path = ROOT, *, channels: tuple[str, ...] | None = None):
        if not (Path(path) / '__manifest').is_dir():
            raise FileNotFoundError('Expected an existing LanceDB archive')
        db = lancedb.connect(path, manifest_enabled=True)
        key = namespace_id(project)
        if key not in db.list_namespaces():
            raise ValueError('Unknown FER project')
        self.samples = []
        selected_channels = tuple(channels) if channels is not None else None
        for scan in sorted(db.list_namespaces([key])):
            ns = [key, scan]
            if 'fer' not in db.list_tables(namespace_path=ns):
                continue
            table = db.open_table('fer', namespace_path=ns)
            is_v2 = 'modality' in table.schema.names
            rows = table.search().where('recorded = true').limit(None).to_arrow()
            for row, label in labeled_rows(rows.to_pylist()):
                names = row.pop('channels')
                if selected_channels is not None:
                    target_channels = selected_channels
                elif is_v2:
                    target_channels = tuple(names)
                else:
                    target_channels = CHANNELS
                if not set(target_channels).issubset(names):
                    raise ValueError(f'Missing requested channels {target_channels} in archive ({names})')
                if not is_v2 and selected_channels is None and len(names) != len(CHANNELS):
                    raise ValueError('Expected four absolute channels; use the Abs-only archive')
                order = [names.index(name) for name in target_channels]
                xy = torch.tensor(row.pop('xy'), dtype=torch.float32)
                flags = torch.tensor(row.pop('flags'), dtype=torch.uint8)
                length = row['length']
                if length <= 0 or xy.shape != (length, len(names), 2) or flags.shape != (length,):
                    raise ValueError('Inconsistent pull length, channels or flags')
                xy = xy[:, order, :]
                for list_key in ('channel_modes', 'channel_coils', 'channel_frequencies_hz',
                                 'pull_nominal_xy', 'viewdef_nominal_xy', 'viewdef_rotation_deg'):
                    if list_key in row and row[list_key]:
                        row[list_key] = [row[list_key][i] for i in order]
                x = rearrange(xy, 'frame channel pair -> (channel pair) frame').contiguous()
                self.samples.append(dict(row, project=project, scan=display_name(scan),
                                         pull_label=label, channels=target_channels, x=x, flags=flags))
        if not self.samples:
            raise ValueError('No recorded FER pulls found')

    def __len__(self):
        return len(self.samples)

    @classmethod
    def from_yaml(cls, data_yaml, path=ROOT, *, project=None, channels=None):
        """Return train, valid and test datasets sharing one CPU cache."""
        from .splits import read_manifest, split_indices
        config = read_manifest(data_yaml)
        dataset = cls(project or config['train'][0][0], path, channels=channels)
        return tuple(Subset(dataset, ids) for ids in split_indices(dataset.samples, config))

    def __getitem__(self, index):
        item = self.samples[index]
        return {**item, 'x': item['x'].clone(), 'flags': item['flags'].clone()}


class FerDataModule(pl.LightningDataModule):
    """Explicit YAML splits or scan holdouts. Prediction covers every pull."""

    def __init__(self, project: str | None = None, path: str | Path = ROOT, *, batch_size=16,
                 num_workers=0, pin_memory=False, val_scans=(), data_yaml=None, channels=None):
        super().__init__()
        self.project, self.path = project, path
        self.data_yaml = data_yaml
        self.channels = channels
        if not project and not data_yaml:
            raise ValueError('Supply data_yaml or a project name')
        if data_yaml and val_scans:
            raise ValueError('Use either data_yaml or val_scans')
        self.val_scans = {val_scans} if isinstance(val_scans, str) else set(val_scans)
        self.loader_options = dict(batch_size=batch_size, num_workers=num_workers,
                                   pin_memory=pin_memory, collate_fn=collate_pulls)
        if num_workers:
            # Avoid forking LanceDB's async runtime.
            self.loader_options['multiprocessing_context'] = 'spawn'
        self.dataset = None

    def setup(self, stage=None):
        if self.dataset is not None:
            return
        if self.data_yaml:
            self.train_set, self.val_set, self.test_set = LanceFerDataset.from_yaml(
                self.data_yaml, self.path, project=self.project, channels=self.channels)
            self.dataset = self.train_set.dataset
            return
        dataset = LanceFerDataset(self.project, self.path, channels=self.channels)
        scans = [s['scan'] for s in dataset.samples]
        if self.val_scans - set(scans) or not set(scans) - self.val_scans:
            raise ValueError('Validation scans must exist and leave at least one training scan')
        self.train_set = Subset(dataset, [i for i, s in enumerate(scans) if s not in self.val_scans])
        self.val_set = Subset(dataset, [i for i, s in enumerate(scans) if s in self.val_scans])
        self.dataset = dataset

    def train_dataloader(self):
        return DataLoader(self.train_set, shuffle=True, **self.loader_options)

    def val_dataloader(self):
        return DataLoader(self.val_set, **self.loader_options) if len(self.val_set) else []

    def test_dataloader(self):
        return DataLoader(self.test_set, **self.loader_options) if self.data_yaml else []

    def predict_dataloader(self):
        return DataLoader(self.dataset, **self.loader_options)
