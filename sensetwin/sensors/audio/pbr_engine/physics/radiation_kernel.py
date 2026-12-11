"""Retarded propagation kernels for reference and listener receivers."""
from __future__ import annotations

import numpy as np

from ..core.constants import C_AIR, PI

REFERENCE_PHASE = "reference"
ABSOLUTE_PHASE = "absolute"


def _phase_offset(phase: str) -> float:
    if phase == REFERENCE_PHASE:
        return 1.0
    if phase == ABSOLUTE_PHASE:
        return 0.0
    raise ValueError(f"Unknown radiation phase mode: {phase!r}")


def propagation_kernel(distances, frequency_hz,
                       phase: str = REFERENCE_PHASE) -> np.ndarray:
    """Free-field kernel with explicit reference or absolute phase."""
    distance = np.asarray(distances, dtype=float)
    frequency = np.asarray(frequency_hz, dtype=float)
    wave = 2.0*PI*frequency/C_AIR
    offset = _phase_offset(phase)
    return np.exp(-1j*wave*(distance-offset))/distance


def retarded_kernel(z_positions, weights, distances, frequency_hz,
                    phase: str = REFERENCE_PHASE) -> np.ndarray:
    """Sum one face side's weighted retarded propagation kernel."""
    total = None
    for (_, side_weight), distance in zip(z_positions, distances):
        term = side_weight*weights*propagation_kernel(
            distance, frequency_hz, phase)
        total = term if total is None else total+term
    if total is not None:
        return total
    return np.zeros(np.shape(weights), dtype=complex)
