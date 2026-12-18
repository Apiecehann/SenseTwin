"""Aggregate manifold work cannot be bounded by its net tangent vector."""
from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import pytest

from sensetwin.sensors.audio.automatic_contact_io import (
    open_automatic_contacts,
)
from tests.sensors.audio.test_automatic_contact_acoustics import (
    capture, summary,
)
from tests.sensors.audio.test_automatic_contact_substep_friction import (
    _derive, _save_capture, _write_sidecar,
)


def _cancelling_summary():
    pair = summary(impulse=0.02, tangent=(1.0e-6, 0.0, 0.0),
                   work=6.954e-5, slip=0.0478, substeps=6, last=5)
    return replace(pair, rolling_work_j=0.0, spin_work_j=0.0)


def test_aggregate_tangent_cancellation_keeps_positive_measured_work(tmp_path):
    captures = (capture(0, _cancelling_summary()),)
    path, _ = _save_capture(tmp_path, captures)
    _write_sidecar(tmp_path / "contact_substeps.npz", captures)
    measured = _derive(tuple(open_automatic_contacts(path).iter_batches()))
    assert measured.diagnostics["substep_friction_work_j"] == pytest.approx(
        6.954e-5)
    assert any(row.power_w > 0.0 for row in measured.friction_sources)


def test_aggregate_work_above_control_total_is_rejected(tmp_path):
    captures = (capture(0, _cancelling_summary()),)
    path, _ = _save_capture(tmp_path, captures)

    def mutate(row, _control, pair, index):
        if index == 0:
            row["friction_work_j"] += pair.friction_work_j

    _write_sidecar(tmp_path / "contact_substeps.npz", captures, mutate)
    with pytest.raises(ValueError, match="friction work total"):
        tuple(open_automatic_contacts(path).iter_batches())


def test_negative_aggregate_work_is_rejected(tmp_path):
    captures = (capture(0, _cancelling_summary()),)
    path, _ = _save_capture(tmp_path, captures)

    def mutate(row, _control, _pair, index):
        if index == 0:
            row["friction_work_j"] = -1.0

    _write_sidecar(tmp_path / "contact_substeps.npz", captures, mutate)
    with pytest.raises(ValueError, match="must be non-negative"):
        tuple(open_automatic_contacts(path).iter_batches())


def test_zero_excitation_outside_friction_span_is_not_unconsumed_work():
    from sensetwin.sensors.audio.automatic_contact_substep_friction import (
        _reject_unconsumed, _Substep,
    )

    row = SimpleNamespace(shape_pairs=((0, 1),), shape0=0, shape1=1)
    record = _Substep(
        0, 1, 0, 0.0, 1.0e-3, 1.0e-3, 0.0, (0.0, 0.0, 0.0),
        0.0, 1.0e-12, (0.0, 0.0, 1.0), (0.0, 0.0, 0.0),
        0., 0., 0., 0., 0.)
    _reject_unconsumed((row,), (record,), set())
