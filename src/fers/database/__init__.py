"""Local FER archive using LanceDB's directory namespace manifest."""
import hashlib
import math
import re
from pathlib import Path

import numpy as np
import pyarrow as pa

from my_pytorch_extension.fer import read_fer, read_fer_metadata

ROOT = Path('outputs/database/absolute')
ROOT_V2 = Path('outputs/database/rft_v2')

SCHEMA = pa.schema([
    ('source', pa.string()), ('sha256', pa.string()), ('channels', pa.list_(pa.string())),
    ('record_id', pa.uint32()), ('tube', pa.string()), ('pull', pa.int32()),
    ('recorded', pa.bool_()), ('timestamp', pa.string()), ('first_block', pa.uint32()),
    ('start', pa.int32()), ('end', pa.int32()), ('length', pa.int32()),
    ('xy', pa.list_(pa.list_(pa.list_(pa.int16(), 2), 4))),
    ('flags', pa.list_(pa.uint8())),
])

SCHEMA_V2 = pa.schema([
    # Provenance & NDT modality
    ('vendor', pa.string()),
    ('instrument', pa.string()),
    ('software', pa.string()),
    ('format_signature', pa.string()),
    ('modality', pa.string()),
    # Source & pull identity
    ('source', pa.string()),
    ('sha256', pa.string()),
    ('record_id', pa.uint32()),
    ('tube', pa.string()),
    ('pull', pa.int32()),
    ('recorded', pa.bool_()),
    ('timestamp', pa.string()),
    ('first_block', pa.uint32()),
    ('start', pa.int32()),
    ('end', pa.int32()),
    ('length', pa.int32()),
    # Flexible multi-channel descriptors (supports Abs + Diff, RFT or ECT)
    ('channels', pa.list_(pa.string())),
    ('channel_modes', pa.list_(pa.string())),
    ('channel_coils', pa.list_(pa.string())),
    ('channel_frequencies_hz', pa.list_(pa.float32())),
    # Calibration & physics references
    ('mv_per_count', pa.float32()),
    ('pull_nominal_xy', pa.list_(pa.list_(pa.float32(), 2))),
    ('viewdef_nominal_xy', pa.list_(pa.list_(pa.float32(), 2))),
    ('viewdef_rotation_deg', pa.list_(pa.float32())),
    # Lossless raw int16 waveform [L, C, 2] and uint8 flags [L]
    ('xy', pa.list_(pa.list_(pa.list_(pa.int16(), 2)))),
    ('flags', pa.list_(pa.uint8())),
], metadata={
    b'schema_version': b'2',
    b'units': b'raw int16 counts; multiply by mv_per_count for mV',
})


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


def _parse_channel_descriptor(name: str) -> tuple[str, str, float]:
    """Return (mode, coil, frequency_hz) from a channel label like 'Abs1 40 Hz' or 'Diff A1_A2 80 Hz'."""
    match = re.fullmatch(r'(.+?)\s+([\d.]+)\s*(k?Hz)', name.strip(), re.I)
    if not match:
        raise ValueError(f'Unrecognized channel descriptor: {name!r}')
    coil, freq_str, unit = match.groups()
    freq_hz = float(freq_str) * (1000.0 if unit.lower() == 'khz' else 1.0)
    mode = 'diff' if coil.lower().startswith('diff') else 'abs'
    return mode, coil, freq_hz


def _pull_nominal(frames: np.ndarray, start: int, end: int) -> list[list[float]]:
    """Compute per-channel gated unflagged median (X0, Y0) in counts."""
    gated = frames[start:end + 1]
    clean = gated[gated['flag'] == 0]
    source = clean if len(clean) else gated
    med = np.median(source['pairs'].astype(np.float32), axis=0)  # [C, 2]
    return med.tolist()


def records_v2(path, folder):
    channels, tubes, signals = read_fer(path)
    meta = read_fer_metadata(path)
    modes, coils, freqs = zip(*(_parse_channel_descriptor(name) for name in channels))
    viewdef_nom = [
        list(meta.viewdef_nominal_xy[name]) if name in meta.viewdef_nominal_xy else None
        for name in channels
    ]
    viewdef_rot = [
        meta.viewdef_rotation_deg[name] if name in meta.viewdef_rotation_deg else None
        for name in channels
    ]
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    rows = []
    for key, tube in tubes.items():
        frames = signals.get(key)
        rows.append(dict(
            vendor=meta.vendor,
            instrument=meta.instrument,
            software=meta.software,
            format_signature=meta.format_signature,
            modality=meta.modality,
            source=path.relative_to(folder).as_posix(),
            sha256=digest,
            record_id=key,
            tube=tube.name,
            pull=tube.pull,
            recorded=frames is not None,
            timestamp=tube.timestamp,
            first_block=tube.first_block,
            start=tube.start,
            end=tube.end,
            length=len(frames) if frames is not None else 0,
            channels=list(channels),
            channel_modes=list(modes),
            channel_coils=list(coils),
            channel_frequencies_hz=list(freqs),
            mv_per_count=meta.mv_per_count,
            pull_nominal_xy=_pull_nominal(frames, tube.start, tube.end) if frames is not None else [],
            viewdef_nominal_xy=viewdef_nom,
            viewdef_rotation_deg=viewdef_rot,
            xy=frames['pairs'].tolist() if frames is not None else [],
            flags=frames['flag'].tolist() if frames is not None else [],
        ))
    return pa.Table.from_pylist(rows, schema=SCHEMA_V2)


def tables(db, ns=()):
    if 'fer' in db.list_tables(namespace_path=list(ns)):
        yield ns, db.open_table('fer', namespace_path=list(ns))
    for child in db.list_namespaces(list(ns)):
        yield from tables(db, (*ns, child))


def ingest(db, folder, project, build=False, *, schema='absolute'):
    if schema not in ('absolute', 'v2'):
        raise ValueError(f'Unsupported schema {schema!r}; expected "absolute" or "v2"')
    builder = records_v2 if schema == 'v2' else records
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
        expected = pa.concat_tables([builder(p, folder) for p in paths])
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
