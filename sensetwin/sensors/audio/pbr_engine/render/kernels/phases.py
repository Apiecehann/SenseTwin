"""Independent zero/pi phase draws for statistical event processes."""
from __future__ import annotations

import numpy as np


def event_phases(seed: int, count: int) -> np.ndarray:
    """Unit signs with zero expected cross-phase between event processes."""
    return np.where(
        np.random.default_rng(seed).integers(0, 2, size=count) == 0,
        -1.0,
        1.0,
    )
