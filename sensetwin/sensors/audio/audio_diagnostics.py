"""Normalize scalar diagnostic inputs without publishing audio."""

from typing import Any

import numpy as np


def diagnostic_vector(value: Any, count: int) -> np.ndarray:
    values = np.asarray(value, dtype=np.float32)
    return np.broadcast_to(values, (count,)).copy()


def valid_diagnostic_envs(pose: np.ndarray, env_mask: np.ndarray | None,
                time_valid: bool) -> np.ndarray:
    valid = np.isfinite(pose).all(axis=1)
    if env_mask is not None:
        mask = np.asarray(env_mask, dtype=bool)
        if mask.shape != valid.shape:
            raise ValueError("env_mask has an invalid shape")
        valid &= mask
    return valid & time_valid
