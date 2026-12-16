"""CPU optical tactile differencing, also usable by offline HDF5 writers."""

import numpy as np


def compute_tactile_diff_u8(
    rgb_u8: np.ndarray,
    baseline_u8: np.ndarray,
    gain: float = 2.0,
) -> np.ndarray:
    """Baseline-subtracted optical tactile image `clip(128 + gain*(I_t - I_0), 0, 255)` for Sim2Real invariance."""
    diff = (rgb_u8.astype(np.float32) - baseline_u8.astype(np.float32)) * float(gain) + 128.0
    return np.clip(np.rint(diff), 0.0, 255.0).astype(np.uint8)
