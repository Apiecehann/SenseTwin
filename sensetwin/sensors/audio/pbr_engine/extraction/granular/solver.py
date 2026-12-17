"""Granular contact solver."""
from __future__ import annotations

import math
import re
import numpy as np
from ...evidence.vessels import funnel_head
from ...evidence.materials import material_name
from ...core.contact_law import hertz_duration, reduced_modulus
from ...material.si.catalog import resolve_si_material

from .surface import G, _discharge, _surface_materials
from ...core.flow import StageFinished
from dataclasses import dataclass
from typing import Any

from .solver_setup import _stage_scene_fields, _stage_contact_setup
from .pose_track import _stage_pose_track
from .solver_tail import (
    _stage_pouring,
    _stage_metered_strikes,
)


@dataclass
class SolverState:
    """Granular scene, contact and meter fields for one solver pass."""

    obs: Any
    scene: Any
    samples: Any
    row: Any
    metadata: Any
    channels: Any
    times: Any
    watts: Any
    joules: Any
    arrivals: Any


def solver_contacts(obs, scene, samples, row, metadata, channels, times, watts, joules, arrivals):
    """Resolve contact partners, deposit delivered work and schedule ballistic landings."""
    from ...evidence.friction_validation import resolve_observation_contact

    resolve_observation_contact(obs)
    state = SolverState(obs=obs, scene=scene, samples=samples, row=row, metadata=metadata, channels=channels, times=times, watts=watts, joules=joules, arrivals=arrivals)
    try:
        _stage_scene_fields(state)
        _stage_contact_setup(state)
        _stage_pose_track(state)

        _stage_pouring(state)
        _stage_metered_strikes(state)
    except StageFinished as done:
        return done.result
