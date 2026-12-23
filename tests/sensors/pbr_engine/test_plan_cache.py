"""Bounded physical bank reuse with independent per-step excitation."""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from fixtures import make_renderer, observation, rail_observation
from sensetwin.sensors.audio.pbr_engine.core.cache import ByteLRU
from sensetwin.sensors.audio.pbr_engine.render import plan_cache
from sensetwin.sensors.audio.pbr_engine.render.rigid.contact import (
    _stage_contact_inputs,
)
from sensetwin.sensors.audio.pbr_engine.render.rigid.mixin import (
    RigidContactState,
)
from sensetwin.sensors.audio.pbr_engine.render.rigid.prepared import (
    _prepare_impact, prepare_rigid_source,
)


@pytest.fixture(autouse=True)
def _clear_cache():
    plan_cache.clear_plan_cache()
    yield
    plan_cache.clear_plan_cache()


def _state(obs):
    renderer = make_renderer()
    state = RigidContactState(obs)
    _stage_contact_inputs(renderer, state)
    return renderer, state


def _compile(state, **overrides):
    args = dict(
        pair_contact_radius_m=state.obs.reduced_contact_radius_m,
        pair_damping_scale=state.obs.source_damping_scale,
        resolved_geometry=state.resolved)
    args.update(overrides)
    return plan_cache.compile_cached_impact(
        state.mat_a, state.mat_b, state.a, state.b, state.events,
        state.table, **args)


def _counted(monkeypatch):
    calls = []
    original = plan_cache.compile_two_body_impact_plan

    def counted(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(plan_cache, "compile_two_body_impact_plan", counted)
    return calls


def test_amplitude_changes_reuse_banks_but_not_contacts(monkeypatch):
    calls = _counted(monkeypatch)
    renderer, state = _state(observation("wood"))
    first = _compile(state)
    state.events = [replace(state.events[0], energy_j=0.007,
                            v_impact_m_s=2.0)]
    second = _compile(state)
    assert len(calls) == 1
    assert first.contacts[0].velocity_m_s != second.contacts[0].velocity_m_s
    assert not np.shares_memory(
        first.body_a.per_event_pickup_gains,
        second.body_a.per_event_pickup_gains)


def test_box_cache_tracks_incident_work_and_speed(monkeypatch):
    calls = _counted(monkeypatch)
    _renderer, state = _state(observation("box"))
    event = state.events[0]
    _compile(state)
    state.events = [replace(event, energy_j=event.energy_j * 0.5)]
    _compile(state)
    state.events = [replace(event, energy_j=None)]
    _compile(state)
    state.events = [replace(
        state.events[0], v_impact_m_s=event.v_impact_m_s * 1.5)]
    _compile(state)
    _compile(state)
    assert len(calls) == 4


def test_material_geometry_and_topology_invalidate(monkeypatch):
    calls = _counted(monkeypatch)
    _renderer, state = _state(observation("wood"))
    _compile(state)
    _compile(state, contact_kd=600.0)
    changed = _state(observation("wood"))[1]
    changed.b = replace(changed.b, dims_m=(0.2, 0.1, 0.05))
    _compile(changed)
    material = _state(observation("wood"))[1]
    material.mat_b = replace(
        material.mat_b, youngs_pa=material.mat_b.youngs_pa * 2.0)
    _compile(material)
    state.events = [replace(state.events[0], time_s=0.02)]
    _compile(state)
    assert len(calls) == 5


def test_lru_entry_and_byte_limits_evict(monkeypatch):
    monkeypatch.setattr(plan_cache, "_CACHE", ByteLRU(
        max_entries=1, max_bytes=64 * 1024 * 1024))
    calls = _counted(monkeypatch)
    _renderer, state = _state(observation("wood"))
    _compile(state)
    _compile(state)
    assert len(calls) == 1
    state.events = [replace(state.events[0], time_s=0.02)]
    _compile(state)
    _compile(state)
    assert len(calls) == 2
    assert plan_cache.cache_stats()["entries"] == 1
    monkeypatch.setattr(plan_cache, "_CACHE", ByteLRU(
        max_entries=8, max_bytes=1))
    _compile(state)
    assert plan_cache.cache_stats()["entries"] == 0


def test_lru_recency_protects_recently_used_plan(monkeypatch):
    monkeypatch.setattr(plan_cache, "_CACHE", ByteLRU(
        max_entries=2, max_bytes=64 * 1024 * 1024))
    calls = _counted(monkeypatch)
    _renderer, state = _state(observation("wood"))
    _compile(state)
    state.events = [replace(state.events[0], time_s=0.02)]
    _compile(state)
    state.events = [replace(state.events[0], time_s=0.005)]
    _compile(state)
    state.events = [replace(state.events[0], time_s=0.03)]
    _compile(state)
    state.events = [replace(state.events[0], time_s=0.005)]
    _compile(state)
    state.events = [replace(state.events[0], time_s=0.02)]
    _compile(state)
    assert len(calls) == 4


def test_none_plan_and_empty_events_are_safe():
    renderer, state = _state(observation("wood"))
    state.n = state.obs.n_samples
    assert _prepare_impact(renderer, state, None, np.ones(state.n)) is None
    state.events = []
    assert _compile(state).contacts == ()
    assert _compile(state).contacts == ()


def test_energy_dependent_held_rail_banks_bypass_cache(monkeypatch):
    calls = _counted(monkeypatch)
    _renderer, state = _state(rail_observation())
    _compile(state)
    state.events = [replace(state.events[0], energy_j=0.001)]
    _compile(state)
    assert len(calls) == 2
    assert plan_cache.cache_stats()["entries"] == 0


def test_cache_hit_matches_fresh_compile_numerically():
    _renderer, state = _state(observation("wood"))
    first = _compile(state)
    state.events = [replace(state.events[0], energy_j=0.003,
                            v_impact_m_s=3.0)]
    cached = _compile(state)
    plan_cache.clear_plan_cache()
    fresh = _compile(state)
    np.testing.assert_array_equal(
        cached.body_a.per_event_pickup_gains,
        fresh.body_a.per_event_pickup_gains)
    np.testing.assert_array_equal(
        cached.body_b.per_event_pickup_gains,
        fresh.body_b.per_event_pickup_gains)
    np.testing.assert_array_equal(
        first.body_a.frequency_hz, fresh.body_a.frequency_hz)


@pytest.mark.parametrize("body", ["wood", "box", "mat", "roll", "nest", "cup"])
def test_prepared_cache_hit_matches_fresh_render(body):
    renderer = make_renderer()
    obs = replace(observation(body), duration_s=0.04, n_samples=1920)
    first = prepare_rigid_source(renderer, obs)
    first.render(renderer, obs)
    changed = replace(obs, events=[replace(
        obs.events[0], energy_j=obs.events[0].energy_j * 0.5,
        v_impact_m_s=obs.events[0].v_impact_m_s * 1.5)])
    cached = prepare_rigid_source(renderer, changed)
    actual, _meta = cached.render(renderer, changed)
    repeated = prepare_rigid_source(renderer, changed)
    hit, _meta = repeated.render(renderer, changed)
    plan_cache.clear_plan_cache()
    fresh = prepare_rigid_source(renderer, changed)
    expected, _meta = fresh.render(renderer, changed)
    np.testing.assert_allclose(actual, expected, rtol=1.0e-6, atol=1.0e-6)
    np.testing.assert_allclose(hit, expected, rtol=1.0e-6, atol=1.0e-6)
