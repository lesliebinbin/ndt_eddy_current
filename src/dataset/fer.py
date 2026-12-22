"""Full, unlabeled RFT pulls from the verified inspection HDF5 layout."""

from pathlib import Path

import h5py
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset


class FerDataset(Dataset):
    """Load recorded pulls into CPU memory once; no open handles in workers.

    x is float32 [12, L] in channel order X0,Y0,...,X5,Y5. Sample gates
    are inclusive indices in the full sequence. No cropping or scaling.
    """

    def __init__(self, path: str | Path = 'data/trial/inspection.h5'):
        self._samples = []
        with h5py.File(path, 'r') as db:
            for inspection, group in db['inspections'].items():
                channels = tuple(group.attrs['channels'])
                for tube, pulls in group.items():
                    for name, rec in pulls.items():
                        attrs = rec.attrs
                        if not attrs['recorded']:
                            continue
                        xy = torch.from_numpy(rec['xy'][:])
                        flags = torch.from_numpy(rec['flags'][:])
                        if (len(channels) != 6 or xy.shape != (flags.numel(), 6, 2)
                                or flags.ndim != 1 or not len(flags)):
                            raise ValueError('Expected a nonempty six-channel pull with one flag per frame')
                        self._samples.append({
                            'x': xy.flatten(1).T.contiguous().float(),
                            'flags': flags,
                            'length': len(flags),
                            'inspection': inspection,
                            'tube': tube,
                            'pull': int(name.removeprefix('pull_')),
                            'channels': channels,
                            'timestamp': attrs['timestamp'],
                            **{k: int(attrs[k]) for k in ('record_id', 'start', 'end', 'first_block')},
                        })

    def __len__(self):
        return len(self._samples)

    def __getitem__(self, index):
        sample = self._samples[index]
        return {**sample, 'x': sample['x'].clone(), 'flags': sample['flags'].clone()}


def collate_pulls(samples):
    """Right-pad to the longest pull. valid=True includes flagged frames; in_gate marks [start, end]."""
    lengths = torch.tensor([s['length'] for s in samples])
    x = pad_sequence([s['x'].T for s in samples], batch_first=True)
    flags = pad_sequence([s['flags'] for s in samples], batch_first=True)
    steps = torch.arange(x.size(1))
    valid = steps < lengths[:, None]
    starts = torch.tensor([s.get('start', 0) for s in samples])
    ends = torch.tensor([s.get('end', s['length'] - 1) for s in samples])
    in_gate = valid & (steps >= starts[:, None]) & (steps <= ends[:, None])
    out = {
        'x': x.transpose(1, 2).contiguous(),
        'flags': flags,
        'lengths': lengths,
        'valid': valid,
        'in_gate': in_gate,
        'metadata': [{k: v for k, v in s.items() if k not in ('x', 'flags', 'length')}
                     for s in samples],
    }
    if samples and 'pull_nominal_xy' in samples[0] and samples[0]['pull_nominal_xy']:
        out['nominal_xy'] = torch.tensor([s['pull_nominal_xy'] for s in samples], dtype=torch.float32)
    return out
