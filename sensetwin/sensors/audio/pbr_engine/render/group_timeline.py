"""Render authored contact-group timelines over one causal clip.

Each event-bearing interval is solved and rendered independently from rest over
the full sample axis. Their pre-microphone pressures add, so a later contact
set cannot erase an earlier group's ring-down. Direct contact radiation belongs
to its event's interval and therefore runs exactly once per event. The summed
pressure is passivity-budgeted once, checked, and converted to clipped PCM.
"""
from __future__ import annotations

import numpy as np

from ..core.constants import AIR_IMPEDANCE, SR
from ..core.contact_force import MeasuredContactPreload
from ..core.contact_record import ContactRecord
from ..physics.group import BoundaryLoad, GroupObject
from ..physics.group.contact_law import compile_group_contact_law
from ..physics.group.timeline import compile_group_timeline
from .constants import GLOBAL_MIC_GAIN
from .group import render_group_plan


def render_group_timeline(renderer, obs, *, direct: bool = True):
    """Compile, render and budget an authored multi-object observation."""
    objects, holds, loads, preloads = _validated_fields(obs)
    timeline = compile_group_timeline(
        objects, holds, obs.events, obs.duration_s, loads,
        friction=obs.contact_mu, preloads=preloads,
    )
    audio = np.zeros(obs.n_samples)
    interval_meta = []
    for index, interval in enumerate(timeline.intervals):
        pressure, meta = _render_interval(
            renderer, obs, interval, index, direct)
        audio += pressure
        interval_meta.append(meta)
    credit = renderer._contact_credit(obs)
    pressure = renderer._budget_pressure(audio, credit)
    pressure = GLOBAL_MIC_GAIN * pressure
    _finite(pressure)
    pcm = np.clip(pressure.astype(np.float32), -1.0, 1.0)
    return pcm, _metadata(timeline, interval_meta, pcm, credit)


def _validated_fields(obs) -> tuple:
    """Validate the authored group vocabulary before compiling physics."""
    if obs.assembly_spec is not None:
        raise ValueError(
            "assembly_spec and group_objects are mutually exclusive"
        )
    objects = _typed_tuple(obs.group_objects, "group_objects", GroupObject)
    holds = _typed_tuple(obs.group_holds, "group_holds", ContactRecord)
    loads = _typed_tuple(obs.group_loads, "group_loads", BoundaryLoad)
    preloads = _typed_tuple(
        obs.group_preloads, "group_preloads", MeasuredContactPreload)
    _require_objects(objects, holds, loads, preloads)
    return objects, holds, loads, preloads


def _require_objects(objects, holds, loads, preloads) -> None:
    if objects:
        return
    _missing_objects(holds, loads, preloads)


def _missing_objects(holds, loads, preloads) -> None:
    if not (holds or loads or preloads):
        raise ValueError("group_impact requires non-empty group_objects")
    raise ValueError("group fields require non-empty group_objects")


def _typed_tuple(values, name: str, expected) -> tuple:
    """Read a passive sequence and require every entry's declared type."""
    items = _sequence(values, name, expected)
    if not all(isinstance(item, expected) for item in items):
        raise ValueError(f"{name} must contain only {expected.__name__}")
    return items


def _sequence(values, name: str, expected) -> tuple:
    if values is None:
        raise ValueError(f"{name} must be a sequence of {expected.__name__}")
    try:
        return tuple(values)
    except TypeError as error:
        raise ValueError(
            f"{name} must be a sequence of {expected.__name__}"
        ) from error


def _render_interval(renderer, obs, interval, index: int, direct: bool):
    """One contact set, rendered from rest across the complete clip."""
    impact = compile_group_contact_law(
        interval.plan, interval.events, contact_kd=obs.contact_kd)
    return render_group_plan(
        renderer, interval.plan, impact, obs.n_samples,
        seed=obs.seed + index, direct=direct, gain=False,
    )


def _finite(pressure) -> None:
    if not np.all(np.isfinite(pressure)):
        raise ValueError("Group timeline pressure must be finite")


def _metadata(timeline, interval_meta, pcm, credit) -> dict:
    radiated = _radiated_energy(pcm)
    credited = float(2.0 * np.sum(credit) / (AIR_IMPEDANCE * SR))
    return {
        "active": True,
        "intervals": timeline.diagnostics.n_intervals,
        "groups": timeline.diagnostics.n_groups,
        "max_groups_per_interval": max(
            (item["groups"] for item in interval_meta), default=0),
        "modes": sum(item["modes"] for item in interval_meta),
        "events": timeline.diagnostics.n_events,
        "filtered_events": timeline.diagnostics.filtered_events,
        "pressure_budget": {
            "credited_work_j": credited,
            "radiated_energy_j": radiated,
            "clipped": bool(np.any(np.abs(pcm) >= 1.0)),
        },
    }


def _radiated_energy(pcm) -> float:
    pressure = pcm.astype(float) / GLOBAL_MIC_GAIN
    return float(4.0 * np.pi * np.sum(pressure ** 2)
                 / (AIR_IMPEDANCE * SR))
