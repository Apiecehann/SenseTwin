"""Complete material preset catalog."""
from __future__ import annotations
from dataclasses import dataclass
import math
import os
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter1d

from .entries_a import MATERIAL_PRESETS_A
from .entries_b import MATERIAL_PRESETS_B


MATERIAL_PRESETS = {**MATERIAL_PRESETS_A, **MATERIAL_PRESETS_B}
