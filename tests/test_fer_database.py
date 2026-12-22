from tempfile import TemporaryDirectory
from pathlib import Path

import lancedb
import numpy as np
import pytest

from fers import database
from my_pytorch_extension.fer import FRAME, Tube


def test_recursive_archive(monkeypatch):
    frames = np.zeros(2, dtype=FRAME)
    frames['pairs'][0, 0] = [-32768, 32767]
    frames['flag'][1] = 255
    tubes = {1: Tube('A01-01', 1, 0, 1, '', 1), 2: Tube('A01-02', 1, 0, 0, '', 0)}
    channels = ['Abs1 40 Hz', 'Diff 40 Hz', 'Abs1 80 Hz', 'Abs2 40 Hz', 'Diff 80 Hz', 'Abs2 80 Hz']
    frames['pairs'][1] = np.arange(12).reshape(6, 2)
    monkeypatch.setattr(database, 'read_fer', lambda p: (channels, tubes, {1: frames}))
    Path('outputs').mkdir(exist_ok=True)
    with TemporaryDirectory(dir='outputs') as temp:
        folder = Path(temp) / 'input'
        section = folder / 'nested' / '2ND PASS FRONT LEFT'
        section.mkdir(parents=True)
        for name in ['a.FER', 'b.fer', 'notes.txt']:
            (section / name).touch()
        db = lancedb.connect(Path(temp) / 'db', manifest_enabled=True)
        base = 'Demo project'
        for build in (True, True, False):
            assert database.ingest(db, folder, base, build) == 1
        (ns, table), = database.tables(db)
        assert tuple(map(database.display_name, ns)) == (base, section.name)
        assert table.count_rows() == 4
        row = table.to_arrow().to_pylist()[0]
        assert row['channels'] == [channels[i] for i in (0, 2, 3, 5)]
        np.testing.assert_array_equal(row['xy'], frames['pairs'][:, [0, 2, 3, 5]])
        assert row['flags'] == [0, 255]
        (section / 'b.fer').write_bytes(b'changed')
        with pytest.raises(ValueError, match='differs'):
            database.ingest(db, folder, base, True)


def test_v2_archive_and_nominalization():
    import torch
    from dataset.lance_fer import ALL_CHANNELS, CHANNELS, LanceFerDataset
    from fers.scaling import MV_PER_COUNT, nominalize_rft, random_complex_rotation
    from my_pytorch_extension.fer import read_fer_metadata

    fer_files = sorted(Path('data/raw').glob('*/*.fer'))
    assert len(fer_files) == 4
    for path in fer_files:
        meta = read_fer_metadata(path)
        assert meta.vendor == 'Russell NDE Systems'
        assert meta.instrument == 'Ferroscope 308'
        assert meta.modality == 'RFT'
        assert meta.mv_per_count == pytest.approx(MV_PER_COUNT)
        assert set(meta.viewdef_nominal_xy) == {
            'Abs1 40 Hz', 'Abs1 80 Hz', 'Diff A1_A2 40 Hz', 'Diff A1_A2 80 Hz'
        }

    ds_all = LanceFerDataset('RFT trial', path='outputs/database/rft_v2')
    assert len(ds_all) == 338
    sample = ds_all[0]
    assert sample['channels'] == ALL_CHANNELS
    assert sample['x'].shape == (12, sample['length'])
    assert sample['modality'] == 'RFT'
    assert sample['vendor'] == 'Russell NDE Systems'
    assert sample['mv_per_count'] == pytest.approx(MV_PER_COUNT)
    assert sample['channel_modes'] == ['abs', 'abs', 'abs', 'abs', 'diff', 'diff']
    assert sample['channel_frequencies_hz'] == [40.0, 80.0, 40.0, 80.0, 40.0, 80.0]
    assert len(sample['pull_nominal_xy']) == 6

    ds_abs = LanceFerDataset('RFT trial', path='outputs/database/rft_v2', channels=CHANNELS)
    assert ds_abs[0]['channels'] == CHANNELS
    assert ds_abs[0]['x'].shape == (8, ds_abs[0]['length'])

    # Abs nominalization must be invariant to arbitrary complex rotation and positive amplitude scale.
    xy = sample['x'].view(6, 2, -1).permute(2, 0, 1)  # [L, 6, 2]
    nom = torch.tensor(sample['pull_nominal_xy'], dtype=torch.float32)  # [6, 2]
    base = nominalize_rft(xy, nom, sample['channel_modes'])
    # Rotate both signal and nominal by the same random per-channel angle & scale by 2.5x.
    gen = torch.Generator().manual_seed(0)
    angles = torch.rand(6, generator=gen) * (2.0 * torch.pi)
    c, s = angles.cos(), angles.sin()
    rot_xy = 2.5 * torch.stack((xy[..., 0] * c - xy[..., 1] * s, xy[..., 0] * s + xy[..., 1] * c), dim=-1)
    rot_nom = 2.5 * torch.stack((nom[..., 0] * c - nom[..., 1] * s, nom[..., 0] * s + nom[..., 1] * c), dim=-1)
    rot_out = nominalize_rft(rot_xy, rot_nom, sample['channel_modes'])
    assert torch.allclose(base[:, :4], rot_out[:, :4], atol=1e-4)
    # Random rotation helper preserves shape and norms.
    aug = random_complex_rotation(xy, generator=torch.Generator().manual_seed(7))
    assert aug.shape == xy.shape
    assert torch.allclose(torch.hypot(aug[..., 0], aug[..., 1]), torch.hypot(xy[..., 0], xy[..., 1]), atol=1e-3)
