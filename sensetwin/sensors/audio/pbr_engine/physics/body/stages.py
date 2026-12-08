"""Body resonator stages: geometry normalization."""
from __future__ import annotations
import math
import numpy as np
from ...core.shapes import SHELLS


def _stage_geometry(state):
    """Resolve body geometry, mass and mode labels."""
    if not math.isfinite(state.structural_damping_scale) or state.structural_damping_scale <= 0.0:
        raise ValueError("Invalid structural damping scale")
    if state.strike_points is None:
        state.strike_points = [(state.geom.radius_m, 0., state.geom.dims_m[1])] if state.geom.shape in SHELLS else [(0., 0., 0.)]
    state.points = np.asarray(state.strike_points, dtype=float).reshape(-1, 3)
    if not np.all(np.isfinite(state.points)):
        raise ValueError("Nonfinite contact position")
    state.modes = []
    state.x, state.y, state.z = state.geom.dims_m
    state.body_mass = state.geom.mass_kg
    state.radiation_area = state.geom.area_m2
    state.normal_area_ratio = 1.
    state.seam_share = 0.0
