"""Silent friction sources sleep before graph planning and credit."""
from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import numpy as np

from test_friction_render import (
    N, _cross_plan, _observation, _source,
)
from sensetwin.sensors.audio.pbr_engine.core.friction_tracks import (
    resample_friction_source_active,
)
from sensetwin.sensors.audio.pbr_engine.render import friction
from sensetwin.sensors.audio.pbr_engine.render import friction_prepared
from sensetwin.sensors.audio.pbr_engine.render import friction_bank
from sensetwin.sensors.audio.pbr_engine.render.friction import (
    friction_credit, friction_credited_work,
)


def _silent(source_id="silent", *, start=0.0, end=0.04):
    return replace(
        _source(source_id, force=0.0, power=0.0),
        start_s=start, end_s=end,
        sample_times_s=np.array([start, start + (end - start) / 2.0]))


def test_core_silence_and_clip_external_sources_return_no_samples():
    for source in (_silent(), _silent(start=0.2, end=0.3)):
        sampled, start = resample_friction_source_active(source, N)
        assert sampled is None
        assert start == 0


def test_core_zero_power_with_traction_remains_active():
    source = _silent()
    source = replace(source, tangential_force_world_n=np.tile(
        [3.0, 0.0, 0.0], (source.n_samples, 1)))
    sampled, start = resample_friction_source_active(source, N)

    assert sampled is not None
    assert start == 0
    assert np.all(sampled.power_w == 0.0)
    assert np.all(sampled.tangential_force_world_n[:, 0] == 3.0)


def test_silent_credit_and_work_are_zero(monkeypatch):
    source = _silent()

    def forbidden(*_args, **_kwargs):
        raise AssertionError("silent credit must not evaluate geometry")

    monkeypatch.setattr(friction, "contact_position", forbidden)
    monkeypatch.setattr(friction, "retarded_span", forbidden)
    obs = _observation((source,))
    np.testing.assert_array_equal(friction_credit(obs), np.zeros(N))
    assert friction_credited_work(obs) == 0.0


def test_prepare_skips_silent_graph_and_registers_no_bank(monkeypatch):
    silent = (_silent(), _silent("outside", start=0.2, end=0.3))
    batch = SimpleNamespace(run=lambda _: None)
    renderer = SimpleNamespace(native_batch=batch)

    def forbidden(*_args, **_kwargs):
        raise AssertionError("silent source must not plan a graph")

    monkeypatch.setattr(friction_bank, "source_plan", forbidden)
    monkeypatch.setattr(friction_prepared, "_plans", forbidden)
    prepared = friction_prepared.prepare_friction_source(
        renderer, _observation(silent))

    assert prepared.sources == ()
    assert prepared.meta["friction_sources"] == 0
    assert prepared.meta["silent_friction_sources"] == 2
    assert prepared.meta["active"] is False
    assert prepared.meta["groups"] == prepared.meta["modes"] == 0


def test_only_active_source_reaches_graph_planning(monkeypatch):
    active = _source("active")
    batch = SimpleNamespace(run=lambda _: None)
    renderer = SimpleNamespace(native_batch=batch)
    original = friction_bank.source_plan
    calls = []

    def counted(obs, source, plans, *, component_cache=None):
        calls.append(source.source_id)
        return original(obs, source, plans, component_cache=component_cache)

    monkeypatch.setattr(friction_bank, "source_plan", counted)
    prepared = friction_prepared.prepare_friction_source(
        renderer, _observation((_silent(), active)),
        plans=((0.0, 0.1, _cross_plan()),))

    assert calls == ["active"]
    assert len(prepared.sources) == 1
    assert prepared.meta["silent_friction_sources"] == 1
    assert prepared.meta["active"] is True
