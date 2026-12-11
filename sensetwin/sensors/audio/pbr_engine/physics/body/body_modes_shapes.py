"""Body resonator calibration for spherical-cap shells."""
from __future__ import annotations
import math
import numpy as np
from ...core.constants import PI
from ..faces import cap
from ..modal.plate import _plate_scale
from ..modal.shell import _shell_modes, cap_mean_square


def _add_bowl(state, add):
    """Add ring, axial and axisymmetric modes of a spherical-cap shell."""
    r, height, gauge = state.geom.dims_m
    ring, axial, _, state.normal_area_ratio = _shell_modes(
        state.mat, state.geom, state.support_table)
    r_norm = np.linalg.norm(state.points[:, :2], axis=1)/r
    z_norm = np.abs(state.points[:, 2])/height
    floor = (r_norm < .45) & (z_norm < .35)
    for order, (fr, fa) in enumerate(zip(ring, axial), start=2):
        shell = np.where(floor, .65*np.minimum(r_norm, 1.)**2, 1.)
        coherence = 2/order if state.resolved_contact else (2/order)**3
        inertia = state.body_mass*cap_mean_square(order, False, r, height)
        add("shell", fr, shell, inertia=inertia, weight=coherence,
            face=cap(r, height, (order, 0)))
        bend = _plate_scale(state.mat, gauge)/(2*PI*r*r)*(
            (PI*r/(2*height))**2+order**2)
        inertia = state.body_mass*cap_mean_square(order, True, r, height)
        add("axial_shell", fa, inertia=inertia, weight=.5*coherence,
            face=cap(r, height, (order, 1)))
    curvature = 2*height/(r*r+height*height)
    breath = state.mat.wave_speed_m_s*curvature/(2*PI*math.sqrt(
        1-state.mat.poisson**2))
    frequency = math.hypot(
        breath, _plate_scale(state.mat, gauge)/r**2)
    add("axisymmetric", frequency, inertia=state.body_mass,
        weight=gauge/r, face=cap(r, height, (0, 0)))
