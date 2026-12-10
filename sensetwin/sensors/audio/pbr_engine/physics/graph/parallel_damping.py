"""Parallel dashpot loss referred to physical modal coordinates."""
from __future__ import annotations

import numpy as np

from ...core.constants import PI


def with_parallel_damping(spec, eta, frequencies, masses):
    """Add c / (2 pi f m) to each coordinate's structural loss factor."""
    eta = np.asarray(eta) * float(spec.structural_damping_scale)
    damping = float(spec.parallel_damping_ns_m)
    if damping <= 0.0:
        return eta
    load = damping / (2.0 * PI * np.asarray(frequencies)
                      * np.asarray(masses))
    return eta + load
