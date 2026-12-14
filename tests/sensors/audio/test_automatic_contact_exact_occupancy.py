"""Exact occupancy model validation and sparse accumulator mask contracts."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from sensetwin.sensors.audio.automatic_contact_model import PairAcousticSummary
from sensetwin.sensors.audio.automatic_contact_friction_sources import (
    occupied_runs,
)
from sensetwin.sensors.audio.automatic_contact_summary_evidence import (
    mask_occupancy,
)
from sensetwin.sim.backends.newton_contact_accumulator_records import (
    PairAcousticSummary as AccumulatorSummary,
)
from sensetwin.sim.backends.newton_contact_accumulator import (
    PairAcousticAccumulator,
)
from tests.sensors.audio.test_automatic_contact_io import _summary
from tests.sim.test_newton_contact_accumulator import (
    _contacts, _model, _pair, _state,
)


@pytest.mark.parametrize("changes, message", [
    ({"occupancy_packed_bits": -1}, "nonnegative bits"),
    ({"occupancy_packed_bits": True}, "integer"),
    ({"occupancy_packed_bits": 1 << 4}, "exceeds"),
    ({"occupancy_packed_bits": 0b1111}, "count"),
    ({"occupancy_packed_bits": 0b1011}, "ordering"),
    ({"world": -1}, "nonnegative"),
    ({"shape0": 1, "shape1": 0}, "canonical"),
])
def test_invalid_exact_occupancy_is_rejected(changes, message):
    with pytest.raises(ValueError, match=message):
        _summary(**changes)


def test_summary_has_no_legacy_representative_impulse():
    summary = _summary()
    assert not hasattr(summary, "first_contact_normal_impulse_ns")
    assert not hasattr(summary, "compatibility_markers")


def test_accumulator_summary_requires_exact_packed_occupancy():
    with pytest.raises(TypeError, match="occupancy_packed_bits"):
        AccumulatorSummary(
            0, 0, 1, 1, 1, 0, 0, 0, 0.1, (0.0, 0.0, 0.0),
            0.0, 0.0, 1.0, (0.0, 0.0, 0.0), (0.0, 0.0, 1.0))


def test_occupancy_has_no_legacy_completeness_switch():
    occupancy = mask_occupancy(0b1, 1, 0.001)
    assert occupancy.mask == 0b1
    assert not hasattr(occupancy, "complete")


def test_friction_has_no_incomplete_occupancy_span_fallback():
    row = SimpleNamespace(
        occupancy=SimpleNamespace(mask=None, complete=False),
        first_offset=0, last_offset=3, start_s=0.0,
        first_contact_s=0.0, occupied_duration_s=0.004)
    with pytest.raises(TypeError):
        occupied_runs(row)


def test_accumulator_records_first_substep_sum_and_sparse_packed_bits():
    accumulator = PairAcousticAccumulator("cpu", 2)
    accumulator.bind(_model())
    state = _state()
    try:
        first = _contacts(
            [(0, 1), (1, 0)],
            [(0, 0, -10, 0, 0, 0), (0, 0, 20, 0, 0, 0)],
            normals=[(0, 0, 1), (0, 0, -1)])
        accumulator.capture(first, state, 0, 0.1)
        accumulator.capture(_pair(force=(0, 0, 100)), state, 3, 0.1)
        accumulator.capture(_contacts([], []), state, 35, 0.1)
        drain = accumulator.read_summary()
        summary = drain.summaries[0]
        assert summary.occupancy_packed_bits == (1 << 0) | (1 << 3)
        assert summary.normal_impulse_ns == pytest.approx(13.0)
        assert summary.first_closing_speed_m_s == pytest.approx(0.0)
        assert len(drain.impact_runs) == 2
        assert drain.impact_runs[0].first_positive_normal_impulse_ns == (
            pytest.approx(3.0))
        assert drain.impact_runs[0].peak_substep_index == 0
        assert drain.impact_runs[1].peak_substep_index == 3
    finally:
        accumulator.close()


def test_accumulator_packs_bits_across_word_boundary_and_rejects_overflow():
    accumulator = PairAcousticAccumulator(
        "cpu", 1, occupancy_substep_capacity=33)
    accumulator.bind(_model())
    try:
        accumulator.capture(_pair(), _state(), 32, 0.1)
        summary = accumulator.read_summary().summaries[0]
        assert summary.occupancy_packed_bits == 1 << 32
        accumulator.capture(_pair(), _state(), 0, 0.1)
        with pytest.raises(ValueError, match="strictly increase"):
            accumulator.capture(_pair(), _state(), 0, 0.1)
        small = PairAcousticAccumulator(
            "cpu", 1, occupancy_substep_capacity=1)
        small.bind(_model())
        try:
            with pytest.raises(ValueError, match="mask capacity"):
                small.capture(_pair(), _state(), 1, 0.1)
        finally:
            small.close()
    finally:
        accumulator.close()
