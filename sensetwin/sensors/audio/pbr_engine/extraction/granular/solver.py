"""Granular contact solver."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ...core.flow import StageFinished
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


def solver_contacts(
    obs, scene, samples, row, metadata,
    channels, times, watts, joules, arrivals,
):
    """Resolve contacts, deposit work and schedule ballistic landings."""
    from ...evidence.friction_validation import resolve_observation_contact

    resolve_observation_contact(obs)

    # Load strike event dependencies only for validated observations.
    from .solver_setup import _stage_scene_fields, _stage_contact_setup

    state = SolverState(
        obs=obs,
        scene=scene,
        samples=samples,
        row=row,
        metadata=metadata,
        channels=channels,
        times=times,
        watts=watts,
        joules=joules,
        arrivals=arrivals,
    )
    try:
        _stage_scene_fields(state)
        _stage_contact_setup(state)
        _stage_pose_track(state)

        _stage_pouring(state)
        _stage_metered_strikes(state)
    except StageFinished as done:
        return done.result
