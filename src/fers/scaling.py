"""Zero-preserving full-scale conversion for signed FER components."""
import numpy as np

INT16_SCALE = 32768.0


def normalize_int16(x):
    values = x.astype(np.float32, copy=False) if isinstance(x, np.ndarray) else x.float()
    return values / INT16_SCALE


def denormalize_int16(x):
    values = x.astype(np.float32, copy=False) if isinstance(x, np.ndarray) else x.float()
    return values * INT16_SCALE
