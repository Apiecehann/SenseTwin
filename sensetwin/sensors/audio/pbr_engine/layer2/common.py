"""Shared constants for the layer2 physics package (transitional hub)."""
from __future__ import annotations

from dataclasses import dataclass, field, replace
import math
from typing import NamedTuple, Sequence

import numpy as np
from numpy.polynomial import legendre
from scipy.linalg import eigh

from ..core.constants import (AIR_IMPEDANCE, AUDIO_BAND_HZ, C_AIR, PI,
                              RHO_AIR)
from ..core.shapes import SHAPES, SHELLS
from ..si_materials import SIMaterialPrior, resolve_si_material
