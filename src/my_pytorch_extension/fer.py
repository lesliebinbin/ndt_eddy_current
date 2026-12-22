"""Experimental reader for the four supplied F308 acquisitions."""
from pathlib import Path
import re
import struct
from typing import NamedTuple

import numpy as np

FRAME = np.dtype([('flag', 'u1'), ('pairs', '<i2', (6, 2))])


class Tube(NamedTuple):
    name: str
    pull: int
    start: int
    end: int
    timestamp: str
    first_block: int


class FerMetadata(NamedTuple):
    format_signature: str
    vendor: str
    instrument: str
    software: str
    modality: str
    mv_per_count: float | None
    viewdef_nominal_xy: dict[str, tuple[float, float]]
    viewdef_rotation_deg: dict[str, float]


_VIEWDEF_CHANNELS = {
    (1, 1): 'Abs1 40 Hz',
    (1, 2): 'Abs1 80 Hz',
    (13, 1): 'Diff A1_A2 40 Hz',
    (13, 2): 'Diff A1_A2 80 Hz',
}


def _parse_viewdef(trailer: bytes) -> tuple[float | None, dict[str, tuple[float, float]], dict[str, float]]:
    """Extract mV/count scale, file-level nominal (X0, Y0) and display rotation from VIEWDEF."""
    pos = 0
    entries = []
    while pos + 10 <= len(trailer) and re.fullmatch(rb'[A-Z0-9_ ]{8}', trailer[pos:pos + 8]):
        name = trailer[pos:pos + 8].decode('ascii')
        length, = struct.unpack_from('<H', trailer, pos + 8)
        entries.append((name, length))
        pos += 10
    viewdef = None
    cur = pos
    for name, length in entries:
        if name == 'VIEWDEF ':
            viewdef = trailer[cur:cur + length].decode('ascii', 'replace')
            break
        cur += length
    if not viewdef:
        return None, {}, {}

    mv_scale = None
    for units in re.finditer(r'(deg|mV),(deg|mV),([\d.]+),([\d.]+)', viewdef):
        u1, u2, s1, s2 = units.groups()
        for unit, val in ((u1, s1), (u2, s2)):
            if unit == 'mV':
                parsed = float(val)
                # 0.152588 in VIEWDEF is the 6-decimal rounding of 5000 / 32768 mV/count (+/-5 V full scale).
                mv_scale = 5000.0 / 32768.0 if abs(parsed - 5000.0 / 32768.0) < 1e-6 else parsed
                break
        if mv_scale is not None:
            break

    nominals: dict[str, tuple[float, float]] = {}
    rotations: dict[str, float] = {}
    pattern = re.compile(
        r',12,(\d+),(\d+),(\d+),(\d+),(\d+),(\d+),([-\d.]+),([-\d.]+),([-\d.]+),([-\d.]+),([-\d.]+),([-\d.]+)'
    )
    for match in pattern.finditer(viewdef):
        kind, freq_idx = int(match.group(2)), int(match.group(3))
        channel = _VIEWDEF_CHANNELS.get((kind, freq_idx))
        if channel is None:
            continue
        rot = float(match.group(8))
        x0, y0 = float(match.group(10)), float(match.group(11))
        # Prefer the XY / polar track (track ID 7/8 or strip track 1/4) consistently; nominal (x0, y0) matches across tracks.
        nominals.setdefault(channel, (x0, y0))
        if int(match.group(1)) in (7, 8) or channel not in rotations:
            rotations[channel] = rot
    return mv_scale, nominals, rotations


def read_fer_metadata(path) -> FerMetadata:
    """Read file-level provenance and VIEWDEF calibration/display metadata from a F308 FER file."""
    data = Path(path).read_bytes()
    if not data.startswith(b'F308    0'):
        raise ValueError('Unsupported FER signature')
    offset, = struct.unpack_from('<I', data, 9)
    trailer_offset = None
    while offset:
        tag, _, start, nxt, first, last, _ = struct.unpack_from('<8s6I', data, offset)
        if tag == b'F308CHAN' and not nxt:
            trailer_offset = start + (last - first + 1) * FRAME.itemsize
        offset = nxt
    trailer = data[trailer_offset:] if trailer_offset is not None else b''
    mv_per_count, nominals, rotations = _parse_viewdef(trailer)
    return FerMetadata(
        format_signature='F308    0',
        vendor='Russell NDE Systems',
        instrument='Ferroscope 308',
        software='Adept Pro',
        modality='RFT',
        mv_per_count=mv_per_count,
        viewdef_nominal_xy=nominals,
        viewdef_rotation_deg=rotations,
    )


def read_fer(path):
    """Return channel labels, tube metadata and structured frames keyed by record ID."""
    data = Path(path).read_bytes()
    if not data.startswith(b'F308    0'):
        raise ValueError('Unsupported FER signature')
    offset, = struct.unpack_from('<I', data, 9)
    previous = number = 0
    tubes, signals, labels = {}, {}, []
    while offset:
        number += 1
        tag, back, start, nxt, first, last, rid = struct.unpack_from('<8s6I', data, offset)
        if back != previous or not offset < start <= (nxt or len(data)) <= len(data):
            raise ValueError(f'Bad block links at {offset}')
        if tag == b'USRDEFDB':
            payload = data[start:nxt]
            for match in re.finditer(rb'\x01\x00....[AC]\d\d-\d\d\x00', payload, re.S):
                fields = struct.unpack_from('<I16s16x3i12x17s29xI', payload, match.start()+2)
                key, name, pull, left, right, stamp, pointer = fields
                if key in tubes:
                    raise ValueError(f'Duplicate record {key}')
                tubes[key] = Tube(name.rstrip(b'\0').decode(), pull, left, right,
                                  stamp.rstrip(b'\0').decode(), pointer)
            for match in re.finditer(rb'\x04\x00....(?:Abs[12]|Diff A1_A2)\x00', payload, re.S):
                index, name, hz = struct.unpack_from('<I16s8xf', payload, match.start()+2)
                if index != len(labels)+1:
                    raise ValueError('Unexpected channel order')
                labels.append(f'{name.rstrip(bytes(1)).decode()} {hz:g} Hz')
        elif tag == b'F308CHAN':
            count = last - first + 1
            stop = start + count * FRAME.itemsize
            if start-offset != 262 or count <= 0 or stop > len(data) or (nxt and stop != nxt):
                raise ValueError(f'Invalid sample extent in block {number}')
            if not nxt and not data.startswith((b'JOBDETLS', b'VIEWDEF '), stop):
                raise ValueError('Unrecognized trailer')
            if rid not in tubes or (first == 0 and tubes[rid].first_block != number):
                raise ValueError(f'Invalid tube reference in block {number}')
            if first != len(signals.get(rid, ())):
                raise ValueError(f'Discontinuous samples for {rid}')
            frames = np.frombuffer(data, FRAME, count, start)
            signals[rid] = np.concatenate([signals[rid], frames]) if first else frames
        else:
            raise ValueError(f'Unknown block {tag!r}')
        previous, offset = offset, nxt
    if len(labels) != 6 or not signals:
        raise ValueError('Expected six channels and at least one recording')
    for key, tube in tubes.items():
        if bool(tube.first_block) != (key in signals):
            raise ValueError(f'Inconsistent pointer for {key}')
        if key in signals and not 0 <= tube.start <= tube.end < len(signals[key]):
            raise ValueError(f'Invalid gate for {key}')
    return labels, tubes, signals
