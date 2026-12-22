import numpy as np


def features(xy, frame_weight=1.0, indices=None, total_length=None):
    """Scale both axes by the same median radius; zero weight ignores order."""
    xy = np.asarray(xy, dtype=np.float64)
    centered = xy - np.median(xy, axis=0)
    scale = np.median(np.linalg.norm(centered, axis=1)) or 1.0
    if indices is None:
        pos = np.linspace(0, frame_weight, len(xy))
    else:
        denom = max(int(total_length or len(xy)) - 1, 1)
        pos = (np.asarray(indices, dtype=np.float64) / denom) * frame_weight
    return np.column_stack((centered / scale, pos))
