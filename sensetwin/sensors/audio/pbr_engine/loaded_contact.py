"""Compatibility facade for the loaded receiver package."""
from __future__ import annotations

import math
import numpy as np
from scipy.linalg import expm
from .layer2_principled import C_AIR, RHO_AIR

from .physics.loaded.kernels import (
    _state_step,
    _tukey_antiderivative,
    _reconstruct_residual_pulse,
    _disk_delay_kernel,
)
from .physics.loaded.receiver import held_receiver

__all__ = [
    "_state_step",
    "_tukey_antiderivative",
    "_reconstruct_residual_pulse",
    "_disk_delay_kernel",
    "held_receiver",
]
