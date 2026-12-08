"""Shared imports and constants for the layer2 physics package."""
from __future__ import annotations

from dataclasses import dataclass, field, replace
import math
from typing import NamedTuple, Sequence

import numpy as np
from numpy.polynomial import legendre
from scipy.linalg import eigh

from ..si_materials import SIMaterialPrior, resolve_si_material

C_AIR = 343.0
RHO_AIR = 1.204
AIR_IMPEDANCE = RHO_AIR * C_AIR
PI = math.pi
AUDIO_BAND_HZ = 20_000.0
SHAPES = {"solid_block", "solid_sphere", "closed_hollow_box", "open_cyl_vessel",
          "thin_bowl_shell", "porous_mat", "flat_table", "flat_plate", "solid_cylinder",
          "fixed_wall", "wire_rack", "stair_tread"}
SHELLS = {"open_cyl_vessel", "thin_bowl_shell"}
