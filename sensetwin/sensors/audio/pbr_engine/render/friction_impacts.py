"""Discrete group impacts sharing a bilateral friction render budget."""
from __future__ import annotations

import numpy as np


def prepare_friction_impacts(renderer, obs) -> tuple:
    """Prepare existing events without finalizing their pressure."""
    if not obs.events:
        return ()
    measured = _measured_impacts(renderer, obs)
    if measured is not None:
        return measured
    return _authored_impacts(renderer, obs)


def _authored_impacts(renderer, obs):
    from .group_prepared import prepare_group_source

    prepared = prepare_group_source(renderer, obs, forced=True)
    intervals = getattr(prepared, "intervals", None)
    if intervals is not None:
        return tuple(intervals)
    return (prepared.prepared,)


def _measured_impacts(renderer, obs):
    if (not getattr(obs, "group_auto_measured", False)
            or not getattr(obs, "group_object_frames", ())):
        return None
    if any(event.contact is None for event in obs.events):
        return None
    from ..physics.group.contact_law import compile_group_contact_law
    from .friction_plan import standalone_impact_plan
    from .group_prepared import prepare_group_render

    return tuple(_prepare_measured_impact(
        renderer, obs, event, index, compile_group_contact_law,
        standalone_impact_plan, prepare_group_render)
        for index, event in enumerate(obs.events))


def _prepare_measured_impact(renderer, obs, event, index, compile_law,
                              standalone_plan, prepare_render):
    plan = standalone_plan(obs, event)
    impact = compile_law(plan, (event,), contact_kd=obs.contact_kd)
    prepared = prepare_render(
        renderer, plan, impact, obs.n_samples, seed=obs.seed + index,
        direct=True, forced=True)
    return _with_direct_transient(prepared)


def _with_direct_transient(prepared):
    from dataclasses import replace
    from .impact_transient import (
        ImpactTransientInput, build_impact_transient,
    )
    from .modal_energy_impact_drives import _event_energy

    sources = _compiled_sources(prepared)
    materials = _event_materials(prepared)
    transient = build_impact_transient(
        ImpactTransientInput(
            _event_energy(prepared, event),
            materials,
            _event_normal(prepared, event),
            _event_position(prepared, event),
            _event_time(prepared, event),
            _compiled_event_pressure(sources, event),
            prescribed=prepared.impact.contacts[event].measured_load
            is not None,
        ) for event in range(len(prepared.impact.contacts)))
    return replace(prepared, direct_transient=transient)


def _compiled_sources(prepared):
    from .modal_energy import ModalEnergyError

    radiation = getattr(prepared, "radiation", None)
    if radiation is None:
        raise ModalEnergyError(
            "Measured impact has no compiled direct radiation source")
    return {event.event_index: event.sources for event in radiation[1]}


def _compiled_event_pressure(sources, event):
    from .modal_energy import ModalEnergyError

    tracks = sources.get(event, ())
    length = max((len(source) for source in tracks), default=0)
    if length <= 0:
        raise ModalEnergyError(
            "Measured impact has no compiled direct radiation source")
    if len(tracks) == 1:
        return tracks[0]
    return _sum_sources(tracks, length)


def _sum_sources(tracks, length):
    pressure = np.zeros(length, dtype=np.float64)
    for source in tracks:
        pressure[:len(source)] += source
    return pressure


def _event_materials(prepared):
    return tuple(sorted({
        str(element.material)
        for group in prepared.plan.groups
        for member in group.group.members
        for element in member.spec.elements
    }))


def _event_normal(prepared, event):
    data = prepared.plan.events[event]
    normal = getattr(getattr(data, "contact", data), "normal", None)
    return normal if normal is not None else (0.0, 0.0, 1.0)


def _event_position(prepared, event):
    data = prepared.plan.events[event]
    return (getattr(data, "position_m", None)
            or prepared.impact.contacts[event].position_m
            or (0.0, 0.0, 0.0))


def _event_time(prepared, event):
    return float(prepared.impact.contacts[event].time_s)


def render_friction_impacts(renderer, impacts, n_samples: int, audio=None):
    """Add impacts to one final channel, allocating only when requested."""
    audio = _impact_accumulator(audio, n_samples)
    for item in impacts:
        _render_impact_into(renderer, item, audio)
    return audio


def _impact_accumulator(audio, n_samples):
    if audio is None:
        return np.zeros(n_samples, dtype=np.float64)
    if audio.shape != (n_samples,):
        raise ValueError("impact accumulator must align with n_samples")
    return audio


def _render_impact_into(renderer, item, audio):
    render_into = getattr(item, "render_raw_into", None)
    if render_into is None:
        raise TypeError("impact rendering requires render_raw_into")
    render_into(renderer, audio)
