import numpy as np


def features(xy, frame_weight=1.0):
    """Scale both axes by the same median radius; zero weight ignores order."""
    xy = np.asarray(xy, dtype=np.float64)
    centered = xy - np.median(xy, axis=0)
    scale = np.median(np.linalg.norm(centered, axis=1)) or 1.0
    return np.column_stack((centered / scale, np.linspace(0, frame_weight, len(xy))))
