"""Read-only regression check against the local inspection snapshot."""
from pathlib import Path
import sys

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from my_pytorch_extension.fer import read_fer


def main():
    data = ROOT / 'data'
    pulls = samples = 0
    with h5py.File(data / 'trial/inspection.h5') as db:
        for path in sorted((data / 'raw').glob('*/*.fer')):
            channels, tubes, signals = read_fer(path)
            group = db['inspections'][path.parent.name]
            assert list(group.attrs['channels']) == channels
            for listing in path.parent.glob('*.tls'):
                assert set(listing.read_text('ascii').splitlines()) == {t.name for t in tubes.values()}
            for key, tube in tubes.items():
                rec = group[tube.name][f'pull_{tube.pull}']
                assert rec.attrs['record_id'] == key
                assert rec.attrs['recorded'] == (key in signals)
                for attr in ('start', 'end', 'timestamp', 'first_block'):
                    assert rec.attrs[attr] == getattr(tube, attr)
                if key in signals:
                    frames = signals[key]
                    np.testing.assert_array_equal(frames['pairs'], rec['xy'][:])
                    np.testing.assert_array_equal(frames['flag'], rec['flags'][:])
                    pulls += 1
                    samples += len(frames)
            print(path.name, len(signals), 'pulls')
    assert (pulls, samples) == (338, 166853)
    print(f'Verified {pulls} pulls, {samples} frames')


if __name__ == '__main__':
    main()
