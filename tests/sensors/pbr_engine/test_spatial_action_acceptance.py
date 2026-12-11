"""Independent acceptance of an authored spatial place/grip/lift sequence.

The fixture states SI poses, ports and measured loads directly. Expectations
below use those authored values rather than another renderer as an oracle.
"""
from __future__ import annotations

from dataclasses import replace
import math

import numpy as np
import pytest

from block_frequency_reference import (
    spectral_peak_frequencies, torsion_frequency,
)
from fixtures import make_renderer
from reference_kernel import ReferenceSymbol
from sensetwin.sensors.audio.pbr_engine.core.constants import (
    AIR_IMPEDANCE, SR,
)
from sensetwin.sensors.audio.pbr_engine.core.observation import RobotSourceSlot
from sensetwin.sensors.audio.pbr_engine.physics.group.contact_law import (
    compile_group_contact_law,
)
from sensetwin.sensors.audio.pbr_engine.render.constants import GLOBAL_MIC_GAIN
from sensetwin.sensors.audio.pbr_engine.render.spatial import (
    render_spatial_48k,
)
from test_spatial_action_fixture import (
    A_DIMS_M, A_ON_B_Z_M, B_DIMS_M, DURATION_S, ENERGY_J, EVENT_TIMES_S,
    LIFT_M, WINDOW_S, scenario,
)


class _SpatialReferenceSymbol(ReferenceSymbol):
    """The reference ABI treats zero-mode quadrature as an absent pointer."""

    def sdt_pbr_render_principled_impacts_quad_listener(self, *args):
        values = list(args)
        if values[1] == 0:
            values[2] = None
        if values[8] == 0:
            values[9] = None
        return super().sdt_pbr_render_principled_impacts_quad_listener(*values)


@pytest.fixture(scope="module")
def renderer():
    return make_renderer()


def _members(interval):
    return {item.id: item for item in interval.plan.groups[0].group.members}


def _compiled_contacts(interval):
    impact = compile_group_contact_law(interval.plan, interval.events)
    return impact.contacts


def test_interval_boundaries_and_endpoint_identities(scenario):
    intervals = scenario.timeline.intervals
    assert len(intervals) == 4
    assert scenario.timeline.diagnostics.filtered_events == 0
    for interval, time_s, ports in zip(
            intervals, EVENT_TIMES_S, scenario.ports):
        assert interval.start_s == pytest.approx(time_s)
        assert len(interval.events) == 1
        assert interval.events[0].contact.time_s == pytest.approx(time_s)
        assert interval.plan.events[0].port_a == ports[0]
        assert interval.plan.events[0].port_b == ports[1]
    assert [item.end_s for item in intervals] == pytest.approx(
        (0.06, 0.10, EVENT_TIMES_S[3]-WINDOW_S, DURATION_S))


def test_endpoint_positions_are_independent_authored_poses(scenario):
    expected = scenario.positions
    for interval, positions in zip(scenario.timeline.intervals, expected):
        contact = _compiled_contacts(interval)[0]
        assert contact.point_a_m == pytest.approx(positions[0])
        assert contact.position_m == pytest.approx(positions[1])
    np.testing.assert_allclose(expected[0], ((0.03, 0, 0.02), (0.03, 0, 0.02)))
    np.testing.assert_allclose(expected[1], ((0.05, 0, 0.02), (0.05, 0, 0.02)))
    np.testing.assert_allclose(expected[2], ((0.05, 0, 0.08), (0.05, 0, 0.08)))
    np.testing.assert_allclose(expected[3], ((0.03, 0, 0.02), (0.03, 0, 0.02)))


def test_lift_retains_a_and_side_grip_is_interval_local(scenario):
    intervals = scenario.timeline.intervals
    expected_pairs = {
        ("B.block.top_left", "A.block.bottom_left"),
        ("B.block.top_right", "A.block.bottom_right"),
    }
    for interval in intervals:
        group = interval.plan.groups[0].group
        assert {(item.port_a, item.port_b) for item in group.contacts} == (
            expected_pairs)
        members = _members(interval)
        relative = np.subtract(
            members["A"].pose.position, members["B"].pose.position)
        assert relative == pytest.approx((0.01, 0, A_ON_B_Z_M))
    assert [len(item.plan.groups[0].group.supports)
            for item in intervals] == [1, 1, 2, 1]
    lifted = _members(intervals[2])
    assert lifted["B"].pose.position == pytest.approx((0, 0, LIFT_M))
    assert lifted["A"].pose.position == pytest.approx(
        (0.01, 0, LIFT_M + A_ON_B_Z_M))
    grip_ports = {
        item.port for item in intervals[2].plan.groups[0].group.supports}
    assert grip_ports == {"B.block.grip_left", "B.block.grip_right"}
    placed = intervals[3].plan.groups[0].group.supports
    assert [item.port for item in placed] == ["B.block.bottom"]


def test_each_interval_has_a_closed_measured_wrench(scenario):
    for interval in scenario.timeline.intervals:
        statics = interval.plan.groups[0].group.statics
        assert statics.residual_evaluated
        assert statics.force_residual_n == pytest.approx((0, 0, 0), abs=1e-12)
        assert statics.moment_residual_nm == pytest.approx(
            (0, 0, 0), abs=1e-12)


def _expected_energy(pcm):
    pressure = np.asarray(pcm, dtype=float) / GLOBAL_MIC_GAIN
    return 4 * math.pi * float(np.sum(pressure ** 2)) / (AIR_IMPEDANCE * SR)


def test_ordered_spatial_pcm_budget_and_silent_robot_source(
        scenario, renderer, monkeypatch):
    monkeypatch.setattr(renderer, "sdt_so", _SpatialReferenceSymbol())
    obs = scenario.observation
    audio, meta = render_spatial_48k(renderer, obs)
    assert audio.shape == (2, obs.n_samples)
    assert audio.dtype == np.float32
    assert np.all(np.isfinite(audio))
    assert meta["microphone_ids"] == ["far", "near"]
    assert not np.array_equal(audio[0], audio[1])
    credited = 4 * ENERGY_J
    assert meta["pressure_budget"]["credited_work_j"] == pytest.approx(
        credited)
    assert meta["pressure_budget"]["source_reference_energy_j"] <= credited
    for channel, metadata in zip(audio, meta["channels"]):
        energy = _expected_energy(channel)
        credit = metadata["pressure_budget"]["listener_credit_work_j"]
        assert 0.0 < energy <= credit
        assert metadata["pressure_budget"]["listener_energy_j"] == (
            pytest.approx(energy, rel=1e-15))
    source = RobotSourceSlot(
        "gripper", "B", "block.side", 0.10, "authored_grip")
    sourced, sourced_meta = render_spatial_48k(
        renderer, replace(obs, robot_source=source))
    np.testing.assert_array_equal(sourced, audio)
    assert sourced_meta == meta


def test_direct_events_radiate_once_without_early_leakage(
        scenario, renderer, monkeypatch):
    calls = []
    original = renderer._radiate_contacts

    def record(audio, plan, pulses, derivatives, seed):
        calls.append(tuple(contact.time_s for contact in plan.contacts))
        return original(audio, plan, pulses, derivatives, seed)

    monkeypatch.setattr(renderer, "_radiate_contacts", record)
    pcm, meta = renderer.render_mono_48k(scenario.observation)
    assert calls == [(time_s,) for time_s in EVENT_TIMES_S]
    assert np.all(np.isfinite(pcm))
    assert meta["events"] == 4 and meta["intervals"] == 4
    assert not meta["pressure_budget"]["clipped"]
    assert np.all(pcm[:round(EVENT_TIMES_S[0] * SR)] == 0.0)


def _assert_torsion_peak(pressure, start, length_m):
    expected = torsion_frequency(length_m)
    peaks = spectral_peak_frequencies(pressure[start:], SR)
    assert np.any(np.abs(peaks-expected) <= 0.05*expected)


def test_each_segment_adds_only_its_own_event_and_ringdown(
        scenario, renderer, monkeypatch):
    import sensetwin.sensors.audio.pbr_engine.render.group_timeline as view
    from sensetwin.sensors.audio.pbr_engine.render.group import (
        render_group_plan,
    )

    reference = make_renderer()
    reference.sdt_so = _SpatialReferenceSymbol()
    pressures = []
    original = view.render_group_plan

    def capture(renderer, plan, impact, n_samples, **kwargs):
        pressure, metadata = original(
            renderer, plan, impact, n_samples, **kwargs)
        pressures.append(pressure.copy())
        return pressure, metadata

    monkeypatch.setattr(view, "render_group_plan", capture)
    pcm, meta = renderer.render_mono_48k(scenario.observation)
    assert len(pressures) == 4
    expected = np.zeros(scenario.observation.n_samples)
    for index, (pressure, interval) in enumerate(
            zip(pressures, scenario.timeline.intervals)):
        time_s = EVENT_TIMES_S[index]
        start = round(time_s * SR)
        assert np.all(pressure[:start] == 0.0)
        segment_energy = (4*math.pi*float(np.sum(pressure**2))
                          / (AIR_IMPEDANCE*SR))
        assert 0.0 < segment_energy <= ENERGY_J*(1.0+1.0e-12)
        impact = compile_group_contact_law(interval.plan, interval.events)
        reference_pressure, _ = render_group_plan(
            reference, interval.plan, impact, scenario.observation.n_samples,
            seed=scenario.observation.seed+index, gain=False)
        np.testing.assert_allclose(
            pressure, reference_pressure, rtol=1.0e-11, atol=1.0e-15)
        _assert_torsion_peak(pressure, start, A_DIMS_M[0])
        if index != 2:
            _assert_torsion_peak(pressure, start, B_DIMS_M[0])
        expected += pressure
    np.testing.assert_array_equal(
        pcm, (GLOBAL_MIC_GAIN * expected).astype(np.float32))
    assert not meta["pressure_budget"]["clipped"]
