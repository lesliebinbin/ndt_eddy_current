"""Local FER archive using LanceDB's directory namespace manifest."""
import hashlib
import re
from pathlib import Path

import pyarrow as pa

from my_pytorch_extension.fer import read_fer

ROOT = Path('outputs/database/absolute')
SCHEMA = pa.schema([
    ('source', pa.string()), ('sha256', pa.string()), ('channels', pa.list_(pa.string())),
    ('record_id', pa.uint32()), ('tube', pa.string()), ('pull', pa.int32()),
    ('recorded', pa.bool_()), ('timestamp', pa.string()), ('first_block', pa.uint32()),
    ('start', pa.int32()), ('end', pa.int32()), ('length', pa.int32()),
    ('xy', pa.list_(pa.list_(pa.list_(pa.int16(), 2), 4))),
    ('flags', pa.list_(pa.uint8())),
])


def labeled_rows(rows):
    files = {s: i for i, s in enumerate(sorted({r['source'] for r in rows}), 1)}
    for row in rows:
        yield row, (f"{row['tube']} · Pull {row['pull']} · Record {row['record_id']}"
                    f" · File {files[row['source']]}")


def namespace_id(name):
    """Reversibly escape unsupported characters and literal escape prefixes."""
    if not name.strip() or name in ('.', '..'):
        raise ValueError('Expected a nonempty namespace name')
    return re.sub(r'_x|[^a-zA-Z0-9_.-]',
                  lambda m: f'_x{ord(m[0][0]):06x}' + m[0][1:], name)


def display_name(key):
    return re.sub(r'_x([0-9a-f]{6})', lambda m: chr(int(m[1], 16)), key)


def scan(folder):
    files = sorted(p for p in folder.rglob('*') if p.is_file() and p.suffix.lower() == '.fer')
    if not files:
        raise ValueError('No FER files found in input folder')
    return files


def records(path, folder):
    channels, tubes, signals = read_fer(path)
    indices = [i for i, name in enumerate(channels) if name.startswith(('Abs1 ', 'Abs2 '))]
    channels = [channels[i] for i in indices]
    if len(channels) != 4 or set(channels) != {f'Abs{r} {hz} Hz' for r in (1, 2) for hz in (40, 80)}:
        raise ValueError('Expected Abs1 and Abs2 at 40 and 80 Hz')
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    rows = []
    for key, tube in tubes.items():
        frames = signals.get(key)
        rows.append(dict(source=path.relative_to(folder).as_posix(), sha256=digest,
                         channels=channels, record_id=key, tube=tube.name, pull=tube.pull,
                         recorded=frames is not None, timestamp=tube.timestamp,
                         first_block=tube.first_block, start=tube.start, end=tube.end,
                         length=len(frames) if frames is not None else 0,
                         xy=frames['pairs'][:, indices, :].tolist() if frames is not None else [],
                         flags=frames['flag'].tolist() if frames is not None else []))
    return pa.Table.from_pylist(rows, schema=SCHEMA)


def tables(db, ns=()):
    if 'fer' in db.list_tables(namespace_path=list(ns)):
        yield ns, db.open_table('fer', namespace_path=list(ns))
    for child in db.list_namespaces(list(ns)):
        yield from tables(db, (*ns, child))


def ingest(db, folder, project, build=False):
    folder = folder.resolve()
    base = namespace_id(project)
    groups = {}
    for path in scan(folder):
        ns = (base, namespace_id(path.parent.name))
        groups.setdefault(ns, []).append(path)
    existing = dict(tables(db))
    if any(ns[0] == base and ns not in groups for ns in existing):
        raise ValueError('Missing scan in input for this project')
    for ns, paths in groups.items():
        expected = pa.concat_tables([records(p, folder) for p in paths])
        if ns not in existing:
            if not build:
                raise ValueError('Missing FER table')
            for depth in range(1, len(ns) + 1):
                part = list(ns[:depth])
                if part[-1] not in db.list_namespaces(part[:-1]):
                    db.create_namespace(part)
            db.create_table('fer', expected, namespace_path=list(ns))
        actual = db.open_table('fer', namespace_path=list(ns)).to_arrow()
        if not actual.equals(expected):
            raise ValueError('FER table differs from source. No overwrite; use a new project.')
    return len(groups)
