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
