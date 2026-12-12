"""Per-observation rigid source plan reuse and legacy parity."""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from fixtures import make_renderer, observation
from sensetwin.sensors.audio.pbr_engine.core.constants import SR
from sensetwin.sensors.audio.pbr_engine.core.microphone import (
    MicrophoneFrame, MicrophonePose, MicrophoneSpec,
)
from sensetwin.sensors.audio.pbr_engine.render import spatial
from sensetwin.sensors.audio.pbr_engine.render.listener import (
    _registered_sources, active_listener,
)
from sensetwin.sensors.audio.pbr_engine.render.prepared import (
    prepare_source_plan,
)


def _pose(x):
    return MicrophonePose((x, 0.0, 0.0))


def _observed(count=4, moving=False, duration_s=0.08):
    base = observation("wood")
    base = replace(base, duration_s=duration_s,
                   n_samples=int(duration_s * SR))
    events = [replace(event, position_m=(0.0, 0.0, 0.0))
              for event in base.events]
    specs = tuple(MicrophoneSpec(f"mic_{index}", _pose(1.0 + index))
                  for index in range(count))
    starts = tuple(spec.pose for spec in specs)
    ends = tuple(_pose(1.0 + index + (0.1 if moving else 0.0))
                 for index in range(count))
    frames = (MicrophoneFrame(0.0, starts),
              MicrophoneFrame(base.duration_s, ends))
    return replace(base, events=events, microphones=specs,
                   microphone_frames=frames)


def _legacy(monkeypatch, renderer, obs):
    monkeypatch.setattr(spatial, "_prepare_source_plan", lambda *args: None)
    return spatial.render_spatial_48k(renderer, obs)


def _assert_metadata_parity(actual, expected):
    actual = dict(actual)
    expected = dict(expected)
    actual_channels = actual.pop("channels")
    expected_channels = expected.pop("channels")
    assert actual == expected
    assert len(actual_channels) == len(expected_channels)
    for actual_channel, expected_channel in zip(
            actual_channels, expected_channels):
        actual_channel = dict(actual_channel)
        expected_channel = dict(expected_channel)
        actual_budget = actual_channel.pop("pressure_budget")
        expected_budget = expected_channel.pop("pressure_budget")
        assert actual_channel == expected_channel
        assert actual_budget.keys() == expected_budget.keys()
        for key in actual_budget.keys() - {"listener_energy_j"}:
            assert actual_budget[key] == expected_budget[key]
        np.testing.assert_allclose(
            actual_budget["listener_energy_j"],
            expected_budget["listener_energy_j"], rtol=1.0e-10, atol=0.0)


def _spies(monkeypatch, renderer):
    from sensetwin.sensors.audio.pbr_engine.render.rigid import (
        contact, finalize)

    calls = {"compile": 0, "pulse": 0, "bank": 0}
    compile_plan = contact.compile_two_body_impact_plan
    compile_rail = finalize.compile_two_body_impact_plan
    prepare = renderer._prepare_principled_pulses
    native = renderer.sdt_so
    name = "sdt_pbr_render_principled_bank_from_pulses"
    bank = getattr(native, name)

    def counted_compile(*args, **kwargs):
        calls["compile"] += 1
        return compile_plan(*args, **kwargs)

    def counted_rail(*args, **kwargs):
        calls["compile"] += 1
        return compile_rail(*args, **kwargs)

    def counted_prepare(*args):
        calls["pulse"] += 1
        return prepare(*args)

    def counted_bank(*args):
        calls["bank"] += 1
        return bank(*args)

    monkeypatch.setattr(
        contact, "compile_two_body_impact_plan", counted_compile)
    monkeypatch.setattr(
        finalize, "compile_two_body_impact_plan", counted_rail)
    monkeypatch.setattr(renderer, "_prepare_principled_pulses", counted_prepare)

    class NativeSpy:
        def __getattr__(self, attribute):
            return getattr(native, attribute)

        def sdt_pbr_render_principled_bank_from_pulses(self, *args):
            return counted_bank(*args)

    renderer.sdt_so = NativeSpy()
    return calls


@pytest.mark.parametrize("count", [1, 2, 4, 8])
def test_rigid_plan_is_compiled_once_and_channels_match_legacy(
        monkeypatch, count):
    renderer = make_renderer()
    obs = _observed(count)
    calls = _spies(monkeypatch, renderer)
    actual, actual_meta = spatial.render_spatial_48k(renderer, obs)
    assert calls["compile"] == 1
    assert calls["pulse"] == 1
    assert calls["bank"] == 2 * (count + 1)
    expected, expected_meta = _legacy(monkeypatch, renderer, obs)
    # Local bank output omits only the sub-micro-Pa post-RT60 decay tail.
    np.testing.assert_allclose(actual, expected, rtol=1.0e-6, atol=1.0e-6)
    _assert_metadata_parity(actual_meta, expected_meta)


def test_moving_rigid_listener_matches_legacy_bitwise(monkeypatch):
    renderer = make_renderer()
    obs = _observed(1, moving=True, duration_s=0.006)
    actual, actual_meta = spatial.render_spatial_48k(renderer, obs)
    expected, expected_meta = _legacy(monkeypatch, renderer, obs)
    np.testing.assert_array_equal(actual, expected)
    assert actual_meta == expected_meta


def test_prepared_arrays_are_readonly_and_released(monkeypatch):
    renderer = make_renderer()
    plan = prepare_source_plan(renderer, _observed(1))
    primary = plan.prepared.primary
    assert primary is not None
    for array in (primary.rows, primary.pulses, primary.derivatives,
                  primary.seating):
        assert not array.flags.writeable
    for event in primary.radiation:
        assert event.coordinate_frame == "group"
        assert all(not source.flags.writeable for source in event.sources)
    plan.close()
    assert plan.prepared is None


def test_missing_position_cleans_listener_context(monkeypatch):
    renderer = make_renderer()
    obs = _observed(1)
    obs.events[0].position_m = None
    with pytest.raises(ValueError, match="position_m"):
        spatial.render_spatial_48k(renderer, obs)
    assert active_listener.get() is None
    assert _registered_sources.get() == ()


def test_consecutive_observations_do_not_share_source_state(monkeypatch):
    renderer = make_renderer()
    calls = _spies(monkeypatch, renderer)
    first = _observed(1)
    second = replace(first, events=[replace(
        first.events[0], energy_j=first.events[0].energy_j * 0.5)])
    spatial.render_spatial_48k(renderer, first)
    actual, _ = spatial.render_spatial_48k(renderer, second)
    assert calls["compile"] == 2
    assert calls["pulse"] == 2
    expected, _ = _legacy(monkeypatch, renderer, second)
    np.testing.assert_allclose(actual, expected, rtol=1.0e-6, atol=1.0e-6)


def test_rail_strike_uses_its_own_prepared_plan(monkeypatch):
    renderer = make_renderer()
    obs = _observed(1)
    obs = replace(obs, mechanism_kind="planar_guided_slide",
                  scene_bodies={"guide_left": {
                      "dims_m": (0.012, 0.38, 0.018),
                      "material": "steel"}})
    obs.events[0].event_role = "rail_clank"
    calls = _spies(monkeypatch, renderer)
    actual, actual_meta = spatial.render_spatial_48k(renderer, obs)
    assert calls["compile"] == 2
    assert calls["pulse"] == 1
    expected, expected_meta = _legacy(monkeypatch, renderer, obs)
    # Local bank output omits only the sub-micro-Pa post-RT60 decay tail.
    np.testing.assert_allclose(actual, expected, rtol=1.0e-6, atol=1.0e-6)
    _assert_metadata_parity(actual_meta, expected_meta)


def test_landing_strike_uses_its_own_prepared_plan(monkeypatch):
    renderer = make_renderer()
    obs = _observed(1)
    obs = replace(obs, mechanism_kind="curved_track_roll")
    obs.events[0].event_role = "landing"
    calls = _spies(monkeypatch, renderer)
    actual, actual_meta = spatial.render_spatial_48k(renderer, obs)
    assert calls["compile"] == 2
    assert calls["pulse"] == 1
    expected, expected_meta = _legacy(monkeypatch, renderer, obs)
    # Local bank output omits only the sub-micro-Pa post-RT60 decay tail.
    np.testing.assert_allclose(actual, expected, rtol=1.0e-6, atol=1.0e-6)
    _assert_metadata_parity(actual_meta, expected_meta)


def test_primary_and_rail_pulse_tables_are_independent():
    renderer = make_renderer()
    obs = _observed(1)
    obs = replace(obs, mechanism_kind="planar_guided_slide",
                  scene_bodies={"guide_left": {
                      "dims_m": (0.012, 0.38, 0.018),
                      "material": "steel"}})
    original = obs.events[0]
    obs.events = [original,
                  replace(original, time_s=0.01, event_role="rail_clank")]
    plan = prepare_source_plan(renderer, obs)
    impacts = (plan.prepared.primary, plan.prepared.rail)
    assert all(impact is not None for impact in impacts)
    assert len({id(impact.pulses) for impact in impacts}) == 2
    assert all(not impact.pulses.flags.writeable for impact in impacts)
    plan.close()


def test_unsupported_rigid_continuation_uses_legacy_path():
    renderer = make_renderer()
    obs = _observed(1)
    obs = replace(obs, power_w_48k=np.ones(obs.n_samples),
                  slip_speed_48k=np.full(obs.n_samples, 0.1))
    assert prepare_source_plan(renderer, obs) is None


def test_other_mechanisms_keep_legacy_entry():
    renderer = make_renderer()
    obs = replace(_observed(1), mechanism_kind="fluid_basin_stir")
    assert prepare_source_plan(renderer, obs) is None


def test_missing_additive_abi_selects_legacy_path(monkeypatch):
    from sensetwin.sensors.audio.pbr_engine.render.prepared import (
        prepare_source_plan,
    )

    renderer = make_renderer()
    native = renderer.sdt_so

    class WithoutAdditive:
        def __getattr__(self, name):
            if name == "sdt_pbr_render_principled_bank_from_pulses":
                raise AttributeError(name)
            return getattr(native, name)

    renderer.sdt_so = WithoutAdditive()
    obs = _observed(1)
    assert prepare_source_plan(renderer, obs) is None
    actual, actual_meta = spatial.render_spatial_48k(renderer, obs)
    expected, expected_meta = _legacy(monkeypatch, renderer, obs)
    # Local bank output omits only the sub-micro-Pa post-RT60 decay tail.
    np.testing.assert_allclose(actual, expected, rtol=1.0e-6, atol=1.0e-6)
    _assert_metadata_parity(actual_meta, expected_meta)
