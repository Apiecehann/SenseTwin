"""Schema-v4 positive pair-impact run acquisition contracts."""
from __future__ import annotations

import pytest
import warp as wp

from sensetwin.sim.backends.newton_contact_accumulator import (
    PairAcousticAccumulator,
)
from tests.sim.test_newton_contact_accumulator import (
    _accumulator, _contacts, _model, _pair, _state,
)
from tests.sim.test_newton_contact_accumulator_staging import (
    _contacts as _cuda_contacts, _model as _cuda_model,
    _state as _cuda_state,
)


def _capture(accumulator, index, impulse):
    force = (0, 0, impulse / 0.1)
    accumulator.capture(_pair(force=force), _state(), index, 0.1)


@pytest.mark.parametrize("restart", ["drain", "reset"])
def test_no_index_capture_uses_contiguous_clock_and_restarts(restart):
    accumulator = _accumulator()
    state = _state()
    accumulator.capture(_pair(), state, dt=0.1)
    accumulator.capture(_contacts([], []), state, dt=0.1)
    accumulator.capture(_pair(), state, dt=0.1)
    if restart == "drain":
        drain = accumulator.read_summary()
        assert drain.substep_count == 3
        assert drain.duration_s == pytest.approx(0.3)
        assert (drain.first_sequence, drain.last_sequence) == (1, 3)
        summary = drain.summaries[0]
        assert summary.occupied_substeps == 2
        assert summary.first_occupied_substep == 0
        assert summary.last_occupied_substep == 2
        assert summary.longest_absent_substeps == 0
        assert [run.first_positive_substep
                for run in drain.impact_runs] == [0, 2]
    else:
        accumulator.reset()
    accumulator.capture(_pair(), state, dt=0.1)
    restarted = accumulator.read_summary()
    assert restarted.substep_count == 1
    assert restarted.duration_s == pytest.approx(0.1)
    assert (restarted.first_sequence, restarted.last_sequence) == (1, 1)
    assert restarted.summaries[0].first_occupied_substep == 0
    assert restarted.summaries[0].last_occupied_substep == 0
    accumulator.close()


@pytest.mark.parametrize("recovery", ["drain", "reset"])
def test_implicit_clock_overflow_is_rejected_and_recovers(recovery):
    accumulator = PairAcousticAccumulator(
        "cpu", 1, occupancy_substep_capacity=4)
    accumulator.bind(_model())
    state = _state()
    try:
        for _ in range(4):
            accumulator.capture(_pair(), state, dt=0.1)
        accumulator.capture(_pair(), state, dt=0.1)
        with pytest.raises(ValueError, match="occupancy_substep_capacity"):
            accumulator.read_summary()
        if recovery == "drain":
            empty = accumulator.read_summary()
            assert empty.substep_count == 0 and not empty.summaries
        else:
            accumulator.reset()
        accumulator.capture(_pair(), state, dt=0.1)
        drain = accumulator.read_summary()
        assert drain.substep_count == 1 and len(drain.summaries) == 1
        assert drain.summaries[0].occupancy_packed_bits == 1
        assert drain.duration_s == pytest.approx(0.1)
        assert (drain.first_sequence, drain.last_sequence) == (1, 1)
    finally:
        accumulator.close()


@pytest.mark.skipif(not wp.get_cuda_devices(), reason="CUDA device required")
def test_graph_replay_implicit_clock_overflow_is_rejected_and_recovers():
    device = "cuda:0"
    accumulator = PairAcousticAccumulator(
        device, 1, occupancy_substep_capacity=4)
    accumulator.bind(_cuda_model(device))
    contacts = _cuda_contacts(device, [(0, 1, False)])
    state = _cuda_state(device)
    stream = wp.Stream(device=accumulator.device)
    try:
        with wp.ScopedStream(stream):
            wp.capture_begin(
                device=accumulator.device, stream=stream,
                force_module_load=False)
            accumulator.capture(contacts, state, dt=0.1)
            graph = wp.capture_end(
                device=accumulator.device, stream=stream)
        with wp.ScopedStream(stream):
            for _ in range(5):
                wp.capture_launch(graph, stream=stream)
            with pytest.raises(ValueError,
                               match="occupancy_substep_capacity"):
                accumulator.read_summary()
            accumulator.reset()
            wp.capture_launch(graph, stream=stream)
            drain = accumulator.read_summary()
        assert drain.substep_count == 1 and len(drain.summaries) == 1
        assert drain.summaries[0].occupancy_packed_bits == 1
        assert drain.duration_s == pytest.approx(0.1)
        assert (drain.first_sequence, drain.last_sequence) == (1, 1)
    finally:
        accumulator.close()


def test_runs_split_on_zero_impulse_and_absence_and_finish_trailing():
    accumulator = _accumulator()
    for index, impulse in enumerate((1.0, 2.0, 0.0, 4.0)):
        _capture(accumulator, index, impulse)
    accumulator.capture(_contacts([], []), _state(), 4, 0.1)
    _capture(accumulator, 5, 8.0)
    drain = accumulator.read_summary(time_s=0.6)
    runs = drain.impact_runs
    assert [run.first_positive_substep for run in runs] == [0, 3, 5]
    assert [run.peak_substep_normal_impulse_ns for run in runs] == [
        2.0, 4.0, 8.0]
    assert [run.peak_substep_index for run in runs] == [1, 3, 5]
    assert [run.rise_normal_impulse_ns for run in runs] == [3.0, 4.0, 8.0]
    assert [run.peak_normal_force_n for run in runs] == pytest.approx(
        [20.0, 40.0, 80.0])
    assert all(not hasattr(run, "sample_index") for run in runs)
    assert drain.substep_count == 6 and drain.time_s == 0.6
    assert drain.duration_s == pytest.approx(0.6)
    summary = drain.summaries[0]
    assert summary.occupied_substeps == 5
    assert summary.normal_impulse_ns == pytest.approx(15.0)
    assert not hasattr(summary, "first_contact_normal_impulse_ns")
    accumulator.close()


def test_first_occupied_zero_row_keeps_geometry_but_not_impact_evidence():
    accumulator = _accumulator()
    _capture(accumulator, 0, 0.0)
    _capture(accumulator, 1, 2.0)
    drain = accumulator.read_summary()
    summary = drain.summaries[0]
    run = drain.impact_runs[0]
    assert summary.first_occupied_substep == 0
    assert run.first_positive_substep == 1
    assert run.first_positive_normal_impulse_ns == pytest.approx(2.0)
    assert len(drain.impact_runs) == 1
    accumulator.close()


def test_representative_geometry_uses_lowest_positive_contact_row():
    accumulator = _accumulator()
    contacts = _contacts(
        [(1, 0), (0, 1)],
        [(0, 0, -10, 0, 0, 0), (0, 0, 20, 0, 0, 0)],
        normals=[(0, 0, 1), (0, 0, -1)],
        points0=[(2, 0, 0), (8, 0, 0)],
        points1=[(0, 0, 0), (0, 0, 0)],
    )
    state = _state(linear=(0, 0, 3))
    accumulator.capture(contacts, state, 0, 0.1)
    drain = accumulator.read_summary()
    run = drain.impact_runs[0]
    assert run.first_positive_normal_impulse_ns == pytest.approx(3.0)
    assert run.first_positive_closing_speed_m_s == pytest.approx(3.0)
    assert run.midpoint_world_m == pytest.approx((1.0, 0.0, 0.0))
    assert run.normal_a_to_b == pytest.approx((0.0, 0.0, -1.0))
    accumulator.close()


def test_peak_ties_choose_lowest_substep_index():
    accumulator = _accumulator()
    _capture(accumulator, 0, 1.0)
    _capture(accumulator, 1, 3.0)
    _capture(accumulator, 2, 3.0)
    drain = accumulator.read_summary()
    run = drain.impact_runs[0]
    assert run.peak_substep_normal_impulse_ns == pytest.approx(3.0)
    assert run.peak_substep_index == 1
    assert run.rise_normal_impulse_ns == pytest.approx(4.0)
    assert run.peak_normal_force_n == pytest.approx(30.0)
    accumulator.close()


def test_rise_impulse_stops_at_peak_and_excludes_later_decay():
    accumulator = _accumulator()
    for index, impulse in enumerate((0.001, 0.002, 0.003, 0.002, 0.001)):
        _capture(accumulator, index, impulse)
    drain = accumulator.read_summary()
    run = drain.impact_runs[0]
    assert run.first_positive_normal_impulse_ns == pytest.approx(0.001)
    assert run.peak_substep_normal_impulse_ns == pytest.approx(0.003)
    assert run.peak_substep_index == 2
    assert run.rise_normal_impulse_ns == pytest.approx(0.006)
    assert run.peak_normal_force_n == pytest.approx(0.03)
    assert run.rise_normal_impulse_ns <= drain.summaries[0].normal_impulse_ns
    assert drain.summaries[0].normal_impulse_ns == pytest.approx(0.009)
    accumulator.close()


def test_rise_impulse_uses_cumulative_substep_sums_not_peak_alone():
    accumulator = _accumulator()
    for index, impulses in enumerate(((0.001, 0.002), (0.003, 0.004),
                                      (0.001, 0.001), (0.005, 0.005))):
        contacts = _contacts(
            [(0, 1), (0, 1)], [(0, 0, value / 0.1, 0, 0, 0)
                              for value in impulses],
            normals=[(0, 0, -1), (0, 0, -1)])
        accumulator.capture(contacts, _state(), index, 0.1)
    run = accumulator.read_summary().impact_runs[0]
    assert run.peak_substep_index == 3
    assert run.rise_normal_impulse_ns == pytest.approx(0.022)
    assert run.peak_normal_force_n == pytest.approx(0.1)
    accumulator.close()


def test_peak_normal_force_is_resolution_invariant():
    forces = []
    for dt in (0.1, 0.01):
        accumulator = _accumulator()
        accumulator.capture(
            _pair(force=(0, 0, 12.9)), _state(), 0, dt)
        forces.append(accumulator.read_summary().impact_runs[0]
                      .peak_normal_force_n)
        accumulator.close()
    assert forces == pytest.approx([12.9, 12.9])


def test_sparse_index_gap_closes_run_without_clock_changes():
    accumulator = _accumulator()
    _capture(accumulator, 0, 1.0)
    _capture(accumulator, 3, 2.0)
    drain = accumulator.read_summary()
    assert [run.first_positive_substep for run in drain.impact_runs] == [0, 3]
    assert drain.substep_count == 4 and drain.duration_s == pytest.approx(0.4)
    assert (drain.first_sequence, drain.last_sequence) == (1, 4)
    accumulator.close()


def test_run_overflow_is_explicit_and_runtime_capacity_is_independent():
    accumulator = PairAcousticAccumulator("cpu", 4, impact_run_capacity=1)
    accumulator.bind(_model())
    _capture(accumulator, 0, 1.0)
    _capture(accumulator, 1, 0.0)
    _capture(accumulator, 2, 1.0)
    drain = accumulator.read_summary()
    assert drain.overflowed and drain.dropped_impact_runs == 1
    assert len(drain.summaries) == 1 and len(drain.impact_runs) == 1
    assert drain.dropped_contact_rows == 0
    accumulator.close()


@pytest.mark.parametrize("capacity", [0, -1, True, 1.5])
def test_invalid_run_capacity_is_rejected(capacity):
    with pytest.raises(ValueError, match="impact_run_capacity"):
        PairAcousticAccumulator("cpu", 4, impact_run_capacity=capacity)


def test_drain_restarts_run_scratch_and_sequence():
    accumulator = _accumulator()
    _capture(accumulator, 0, 1.0)
    assert len(accumulator.read_summary().impact_runs) == 1
    _capture(accumulator, 0, 2.0)
    drain = accumulator.read_summary()
    assert drain.substep_count == 1
    assert not hasattr(drain.impact_runs[0], "sample_index")
    assert drain.impact_runs[0].first_positive_substep == 0
    accumulator.close()


def test_runs_carry_measured_v5_motion_fields():
    from sensetwin.sensors.audio.automatic_contact_runtime import (
        _audio_impacts,
    )

    accumulator = _accumulator()
    accumulator.capture(_contacts([], []), _state(), 0, 0.1)
    accumulator.capture(
        _pair(force=(0, 0, 10)),
        _state(linear=(1, 2, 3), angular=(0.1, 0.2, 0.3)), 1, 0.1)
    accumulator.capture(
        _pair(force=(0, 0, 30)),
        _state(linear=(4, 5, 6), angular=(0.1, 0.2, 0.3)), 2, 0.1)
    run = accumulator.read_summary().impact_runs[0]
    assert run.first_positive_relative_normal_speed_m_s == pytest.approx(3.0)
    assert run.post_peak_relative_velocity_m_s == pytest.approx((4, 5, 6))
    assert run.post_peak_relative_angular_velocity_rad_s == pytest.approx(
        (0.1, 0.2, 0.3))
    assert run.substep_time_s == pytest.approx(0.1)
    converted = _audio_impacts((run,), 7)[0]
    assert converted.post_peak_relative_velocity_m_s == pytest.approx(
        (4, 5, 6))
    assert converted.sample_index == 7
    accumulator.close()
