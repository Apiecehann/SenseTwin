"""The public renderer accepts authored multi-object group observations."""
from __future__ import annotations

from dataclasses import replace
import math

import numpy as np
import pytest

import group_cases as cases
from fixtures import make_renderer
from sensetwin.sensors.audio.pbr_engine.core.constants import (
    AIR_IMPEDANCE,
    SR,
)
from sensetwin.sensors.audio.pbr_engine.core.observation import (
    CausalSceneObservation,
    DiscreteStrikeEvent,
    RobotSourceSlot,
)
from sensetwin.sensors.audio.pbr_engine.physics.group import BoundaryLoad
from sensetwin.sensors.audio.pbr_engine.render.constants import GLOBAL_MIC_GAIN
from test_group_plan import measured_preloads
from test_group_render import _authored_observation


@pytest.fixture
def renderer():
    return make_renderer()


def _event(port_a, port_b, time_s, energy_j=0.0001):
    return DiscreteStrikeEvent(
        time_s, energy_j, v_impact_m_s=0.5,
        contact=cases.strike(port_a, port_b, time_s),
    )


def _observation():
    objects = cases.split_objects()
    holds = (
        cases.hold("bench_a.plate.p0", "A.block.p0", duration_s=0.1),
        cases.hold("bench_b.plate.p0", "B.block.p0", duration_s=0.1),
    )
    events = [
        _event("A.block.p0", "bench_a.plate.p0", 0.01),
        _event("B.block.p0", "bench_b.plate.p0", 0.02),
    ]
    return CausalSceneObservation(
        "group_impact", 0.1, int(0.1 * SR), 17,
        group_objects=objects, group_holds=holds, events=events,
        group_preloads=measured_preloads(objects, holds),
        power_w_48k=np.ones(int(0.1 * SR)),
    )


def test_public_entry_renders_multi_object_pcm_and_group_metadata(renderer):
    obs = _observation()
    pcm, meta = renderer.render_stream_window(obs)
    assert pcm.shape == (obs.n_samples,)
    assert pcm.dtype == np.float32
    assert np.all(np.isfinite(pcm))
    assert float(np.max(np.abs(pcm))) > 0.0
    assert meta["groups"] == 4
    assert meta["max_groups_per_interval"] == 2
    assert meta["intervals"] == 2
    assert meta["events"] == 2
    assert meta["filtered_events"] == 0
    assert meta["modes"] > 0
    assert meta["pressure_budget"]["source_reference_energy_j"] > 0.0


def test_boundary_loads_use_the_declared_group_type(renderer):
    load = BoundaryLoad("A.block.p0", (0.0, 0.0, 0.0))
    pcm, meta = renderer.render_stream_window(replace(
        _observation(), group_loads=(load,)))
    assert np.all(np.isfinite(pcm))
    assert meta["groups"] == 4


def test_filtered_events_are_counted_without_changing_pcm(renderer):
    obs = _observation()
    plain, _ = renderer.render_stream_window(obs)
    outside = _event("A.block.p0", "bench_a.plate.p0", obs.duration_s)
    pcm, meta = renderer.render_stream_window(replace(
        obs, events=[*obs.events, outside]))
    np.testing.assert_array_equal(pcm, plain)
    assert meta["events"] == 2
    assert meta["filtered_events"] == 1


def test_robot_source_is_explicitly_ignored(renderer):
    obs = _observation()
    source = RobotSourceSlot(
        "robot", "bench_a", "plate.p0", 0.03, "authored")
    plain, plain_meta = renderer.render_stream_window(obs)
    sourced, sourced_meta = renderer.render_stream_window(
        replace(obs, robot_source=source))
    np.testing.assert_array_equal(sourced, plain)
    assert sourced_meta == plain_meta


def test_assembly_and_group_objects_are_mutually_exclusive(renderer):
    with pytest.raises(ValueError, match="mutually exclusive"):
        renderer.render_stream_window(replace(
            _observation(), assembly_spec=cases.plate_scene()))


@pytest.mark.parametrize("field", ["group_holds", "group_loads"])
def test_group_records_require_objects(renderer, field):
    obs = _observation()
    values = obs.group_holds if field == "group_holds" else (object(),)
    with pytest.raises(ValueError, match="require non-empty group_objects"):
        renderer.render_stream_window(replace(
            obs, group_objects=(), **{field: values}))


@pytest.mark.parametrize("field", [
    "group_objects", "group_holds", "group_loads",
])
def test_group_fields_reject_wrong_entry_types(renderer, field):
    with pytest.raises(ValueError, match="must contain only"):
        renderer.render_stream_window(replace(
            _observation(), **{field: (object(),)}))


def test_extreme_energy_stays_finite_passive_and_clipped(renderer):
    obs = _observation()
    energy_j = 10000.0
    events = [
        replace(obs.events[0], energy_j=energy_j,
                v_impact_m_s=None),
        replace(obs.events[1], energy_j=energy_j,
                v_impact_m_s=None),
    ]
    power = np.full(obs.n_samples, 1.0e6)
    extreme = replace(obs, events=events, power_w_48k=power)
    pcm, meta = renderer.render_stream_window(extreme)
    assert np.all(np.isfinite(pcm))
    assert float(np.max(np.abs(pcm))) <= 1.0
    pressure = pcm.astype(float) / GLOBAL_MIC_GAIN
    radiated = float(
        4.0 * math.pi * np.sum(pressure ** 2) / (AIR_IMPEDANCE * SR))
    incoming = float(np.sum(power)) / SR + sum(
        event.energy_j for event in events)
    assert 0.0 < radiated <= incoming
    assert meta["pressure_budget"]["credited_work_j"] == pytest.approx(
        incoming)
    assert meta["pressure_budget"]["source_reference_energy_j"] == pytest.approx(
        radiated)


def _public_cases():
    return (
        _authored_observation("group_impact"),
        _authored_observation("assembly_impact"),
        _observation(),
    )


@pytest.mark.parametrize("obs", _public_cases(),
                         ids=["group", "assembly", "timeline"])
def test_public_entries_share_the_finalizer(renderer, monkeypatch, obs):
    calls = []
    original = renderer._finalize_pressure

    def record(pressure, observation):
        calls.append(observation)
        return original(pressure, observation)

    monkeypatch.setattr(renderer, "_finalize_pressure", record)
    pcm, meta = renderer.render_stream_window(obs)
    assert calls == [obs]
    assert pcm.dtype == np.float32
    assert np.all(np.isfinite(pcm))
    pressure = pcm.astype(float) / GLOBAL_MIC_GAIN
    expected = 4 * math.pi * np.sum(pressure ** 2) / (AIR_IMPEDANCE * SR)
    assert meta["pressure_budget"]["source_reference_energy_j"] == pytest.approx(
        expected, rel=1e-15)


@pytest.mark.parametrize("kind", ["group_impact", "assembly_impact"])
def test_low_energy_public_entry_does_not_clip(renderer, kind):
    pcm, meta = renderer.render_stream_window(_authored_observation(kind))
    assert pcm.dtype == np.float32
    assert np.all(np.isfinite(pcm))
    assert 0.0 < float(np.max(np.abs(pcm))) < 1.0
    assert not meta["pressure_budget"]["clipped"]


@pytest.mark.parametrize("kind", ["group_impact", "assembly_impact"])
def test_hundredth_joule_public_entry_peaks_at_one(
        renderer, monkeypatch, kind):
    obs = _authored_observation(kind)
    event = replace(obs.events[0], energy_j=1 / 100, v_impact_m_s=None)
    obs = replace(obs, events=[event])

    def overdriven(*args, **kwargs):
        return np.full(obs.n_samples, 1.0e3), {}

    monkeypatch.setattr(
        "sensetwin.sensors.audio.pbr_engine.render.group.render_group_plan",
        overdriven,
    )
    pcm, meta = renderer.render_stream_window(obs)
    assert pcm.dtype == np.float32
    assert np.all(np.isfinite(pcm))
    assert float(np.max(np.abs(pcm))) == 1.0
    assert meta["pressure_budget"]["clipped"]
