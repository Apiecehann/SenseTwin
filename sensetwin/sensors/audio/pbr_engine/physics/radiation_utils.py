"""Shared numeric validation for modal radiation sources."""
from __future__ import annotations

import numpy as np


def mode_scale(scale, count: int) -> np.ndarray:
    values = np.asarray(scale, dtype=float)
    if values.ndim == 0:
        values = np.full(count, float(values))
    validate_scale(values, count)
    return values


def validate_scale(values, count):
    if values.shape != (count,):
        raise ValueError("Radiation scale must be scalar or per-mode")
    if not np.all(np.isfinite(values)):
        raise ValueError("Radiation scale must be finite")


def distance(positions, anchor) -> np.ndarray:
    values = np.linalg.norm(np.asarray(positions) - anchor, axis=-1)
    if not np.all(np.isfinite(values)) or np.any(values <= 0.0):
        raise ValueError("A compact radiation receiver needs nonzero distance")
    return values
