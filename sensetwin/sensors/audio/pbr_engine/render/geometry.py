"""Geometry mechanisms for the acoustic renderer."""
from __future__ import annotations

import math
import numpy as np
from ..core.constants import SR
from ..core.filters import lfilter
from .geometry_parts import _resolve_contact_geometry


class GeometryMixin:
    @staticmethod
    def _contact_geometry(obs):
        return _resolve_contact_geometry(obs)

    @staticmethod
    def _smooth_contact_patch(obs):
        return (obs.mechanism_kind == "planar_guided_slide"
                and bool(obs.scene_bodies or obs.specimen_dims_m or obs.primary_dims_m))

    @staticmethod
    def _seating_decay(obs, contacts, moving, receiver):
        n = obs.n_samples
        decay = np.ones(n)
        if moving.support_boundary != "nested_in_vessel" or not contacts:
            return decay
        start = int(min(c.time_s for c in contacts)*SR)
        speed = obs.slip_speed_48k if len(obs.slip_speed_48k) == n else np.zeros(n)
        # After first contact the local settling distance is of order a sheet
        # thickness. Use the free-fall time across the mean contacting gauge.
        t_relax = math.sqrt((moving.dims_m[2]+receiver.dims_m[2])/9.81)
        a = -math.expm1(-1/(t_relax*SR))
        # A past rim contact enables seating. Continuing motion unloads the damper.
        seated = np.exp(-np.abs(speed[start:])/(receiver.wall_thickness_m/t_relax))
        fraction = lfilter([a], [1., a-1.], seated)
        # Once the two shells actually seat, their interface dashpot is a
        # persistent load on the common motion. An isolated strike has no
        # such post-release load.
        overlap = min(moving.dims_m[2]/moving.dims_m[1], receiver.dims_m[2]/receiver.dims_m[1])
        seating_rate = max(0., obs.contact_kd or 0.)*overlap/(2*(moving.mass_kg+receiver.mass_kg))
        decay[start:] = np.exp(-fraction*(1/t_relax+seating_rate)/SR)
        return decay
