"""Bounded reuse of rigid impact modal banks with matching footprints."""
from __future__ import annotations

from dataclasses import fields, is_dataclass, replace
import hashlib

import numpy as np

from ..core.cache import ByteLRU
from ..physics.impact.contact_plan import compile_contact_plan
from ..physics.impact.plan import ImpactPlanState, compile_two_body_impact_plan
from ..physics.impact.stages import (
    _stage_contact_fields, _stage_event_kinematics, _stage_modal_banks,
)

_CACHE = ByteLRU(max_entries=64, max_bytes=64 * 1024 * 1024)


def compile_cached_impact(mat_a, mat_b, geom_a, geom_b, events,
                          support_table=None, *, compiler=None, **kwargs):
    """Reuse modal banks while rebuilding every event's excitation and laws."""
    events = tuple(events)
    if not _cacheable(geom_a, geom_b, kwargs):
        return _compile(compiler, mat_a, mat_b, geom_a, geom_b, events,
                        support_table, kwargs)
    key = _key(mat_a, mat_b, geom_a, geom_b, events, support_table, kwargs)
    banks = _CACHE.get(key)
    if banks is None:
        plan = _compile(compiler, mat_a, mat_b, geom_a, geom_b, events,
                        support_table, kwargs)
        _CACHE.put(key, _raw_banks(
            mat_a, mat_b, geom_a, geom_b, events, support_table, kwargs))
        return plan
    local = tuple(_local_bank(bank) for bank in banks)
    return compile_contact_plan(
        mat_a, mat_b, geom_a, geom_b, *local, events,
        support_table=support_table, **kwargs)


def _compile(compiler, mat_a, mat_b, geom_a, geom_b, events, table, kwargs):
    compile_plan = compiler or compile_two_body_impact_plan
    return compile_plan(
        mat_a, mat_b, geom_a, geom_b, events, table, **kwargs)


def _cacheable(geom_a, geom_b, kwargs):
    """Held rail bank pickups depend on strike energy, not just topology."""
    resolved = kwargs.get("resolved_geometry", False) or (
        kwargs.get("pair_contact_radius_m") is not None)
    held_rail = (resolved and geom_b.support_boundary == "rail_supported"
                 and geom_b.contact_model == "plate"
                 and geom_a.contact_model == "cylinder")
    return not held_rail


def _key(mat_a, mat_b, geom_a, geom_b, events, table, kwargs):
    panel = "box" in (geom_a.contact_model, geom_b.contact_model)
    strikes = tuple(_event_key(event, panel) for event in events)
    payload = (mat_a, mat_b, geom_a, geom_b, table, strikes, kwargs)
    return hashlib.sha256(repr(_freeze(payload)).encode()).digest()


def _event_key(event, panel):
    """Panel strike radii depend on incident work or approach speed."""
    names = ("time_s", "point_a", "point_b", "a_on_support", "contact_kd",
             "measured_load", "load_intervals")
    if panel:
        names += ("energy_j", "v_impact_m_s")
    return tuple(getattr(event, name) for name in names)


def _freeze(value):
    if is_dataclass(value):
        return tuple((field.name, _freeze(getattr(value, field.name)))
                     for field in fields(value))
    if isinstance(value, dict):
        return tuple((key, _freeze(item)) for key, item in sorted(
            value.items(), key=lambda row: repr(row[0])))
    return _freeze_sequence(value)


def _freeze_sequence(value):
    if isinstance(value, np.ndarray):
        return (value.dtype.str, value.shape, value.tobytes())
    if isinstance(value, (list, tuple)):
        return tuple(_freeze(item) for item in value)
    return value


def _raw_banks(mat_a, mat_b, geom_a, geom_b, events, table, kwargs):
    """Build the banks before per-event passivity and plastic scaling."""
    state = ImpactPlanState(
        mat_a, mat_b, geom_a, geom_b, events, table,
        kwargs.get("contact_kd"), kwargs.get("pair_contact_radius_m"),
        kwargs.get("resolved_geometry", False),
        kwargs.get("pair_damping_scale"))
    _stage_contact_fields(state)
    _stage_event_kinematics(state)
    _stage_modal_banks(state)
    return tuple(_frozen_bank(bank) for bank in state.banks)


def _frozen_bank(bank):
    arrays = {}
    for name in ("frequency_hz", "rt60_s", "mass_kg", "radiation_gain",
                 "per_event_pickup_gains", "loss_eta", "plate_wavenumbers",
                 "radiation_resistance"):
        value = getattr(bank, name)
        if isinstance(value, np.ndarray):
            value.setflags(write=False)
            arrays[name] = value
    return replace(bank, **arrays)


def _local_bank(bank):
    pickups = bank.per_event_pickup_gains.copy()
    return replace(bank, per_event_pickup_gains=pickups)


def cache_stats() -> dict:
    """Expose retained entry and byte counts for diagnostics and tests."""
    return dict(_CACHE.byte_stats)


def clear_plan_cache() -> None:
    """Release all retained bank templates."""
    global _CACHE
    _CACHE = ByteLRU(max_entries=64, max_bytes=64 * 1024 * 1024)
