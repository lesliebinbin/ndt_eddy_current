"""Scaling, mV calibration, and RFT nominalization helpers for FER signals."""
import math

import numpy as np
import torch

INT16_SCALE = 32768.0
MV_PER_COUNT = 5000.0 / 32768.0  # Verified from Adept Pro VIEWDEF (0.152588 mV/count, +/-5 V full scale)
RFT_ABS_SCALE = 0.1              # Training P90 of |dPhase (rad)| and |dLogAmp (np)| on in-gate clean frames
RFT_DIFF_MV_SCALE = 5.0          # Training P90 of |Diff dX/dY (mV)| on in-gate clean frames


def normalize_int16(x):
    values = x.astype(np.float32, copy=False) if isinstance(x, np.ndarray) else x.float()
    return values / INT16_SCALE


def denormalize_int16(x):
    values = x.astype(np.float32, copy=False) if isinstance(x, np.ndarray) else x.float()
    return values * INT16_SCALE


def counts_to_mv(x, mv_per_count: float = MV_PER_COUNT):
    values = x.astype(np.float32, copy=False) if isinstance(x, np.ndarray) else x.float()
    return values * mv_per_count


def nominalize_rft(xy: torch.Tensor, nominal_xy: torch.Tensor, modes: tuple[str, ...] | list[str],
                   *, mv_per_count: float = MV_PER_COUNT, eps: float = 1e-6) -> torch.Tensor:
    """Convert raw [..., L, C, 2] counts into Adept-Pro-style nominalized features.

    - 'abs' channels: (atan2(Im(z / z_ref), Re(z / z_ref)), ln(|z| / |z_ref|)) in (rad, neper)
      — invariant to arbitrary probe/cable phase rotation and gain scale.
    - 'diff' channels: (X - X0, Y - Y0) * mv_per_count in mV — centered at intact-tube baseline.
    """
    xy = xy.float()
    nom = nominal_xy.to(device=xy.device, dtype=xy.dtype)
    while nom.ndim < xy.ndim:
        nom = nom.unsqueeze(-3)
    out = torch.empty_like(xy)
    for i, mode in enumerate(modes):
        zx, zy = xy[..., i, 0], xy[..., i, 1]
        rx, ry = nom[..., i, 0], nom[..., i, 1]
        if mode == 'abs':
            denom = (rx * rx + ry * ry).clamp_min(eps * eps)
            # Complex ratio w = z / z_ref
            wx = (zx * rx + zy * ry) / denom
            wy = (zy * rx - zx * ry) / denom
            phase = torch.atan2(wy, wx)
            mag_z = torch.hypot(zx, zy).clamp_min(eps)
            mag_r = torch.hypot(rx, ry).clamp_min(eps)
            out[..., i, 0] = phase
            out[..., i, 1] = torch.log(mag_z / mag_r)
        else:
            out[..., i, 0] = (zx - rx) * mv_per_count
            out[..., i, 1] = (zy - ry) * mv_per_count
    return out


def denormalize_rft(features: torch.Tensor, nominal_xy: torch.Tensor, modes: tuple[str, ...] | list[str],
                    *, mv_per_count: float = MV_PER_COUNT) -> torch.Tensor:
    """Invert nominalize_rft from [..., L, C, 2] back to raw (X, Y) counts."""
    features = features.float()
    nom = nominal_xy.to(device=features.device, dtype=features.dtype)
    while nom.ndim < features.ndim:
        nom = nom.unsqueeze(-3)
    out = torch.empty_like(features)
    for i, mode in enumerate(modes):
        f0, f1 = features[..., i, 0], features[..., i, 1]
        rx, ry = nom[..., i, 0], nom[..., i, 1]
        if mode == 'abs':
            scale = torch.exp(f1.clamp(-6.0, 6.0))
            cos_p, sin_p = torch.cos(f0), torch.sin(f0)
            out[..., i, 0] = scale * (rx * cos_p - ry * sin_p)
            out[..., i, 1] = scale * (rx * sin_p + ry * cos_p)
        else:
            out[..., i, 0] = rx + f0 / mv_per_count
            out[..., i, 1] = ry + f1 / mv_per_count
    return out


def random_complex_rotation(xy: torch.Tensor, generator: torch.Generator | None = None) -> torch.Tensor:
    """Apply an independent uniform random 2D rotation per channel to [..., L, C, 2] X/Y pairs."""
    c = xy.size(-2)
    angles = torch.rand(c, device=xy.device, generator=generator) * (2.0 * math.pi)
    cos_a, sin_a = angles.cos(), angles.sin()
    x, y = xy[..., 0], xy[..., 1]
    return torch.stack((x * cos_a - y * sin_a, x * sin_a + y * cos_a), dim=-1)
