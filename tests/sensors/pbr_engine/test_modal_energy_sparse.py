"""Sparse interval audits preserve continuous native modal state."""
from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from test_friction_render import _bank, _renderer
from test_native_parity import native_lib  # noqa: F401
from sensetwin.sensors.audio.pbr_engine.render import modal_energy
from sensetwin.sensors.audio.pbr_engine.render import native_batch as abi
from sensetwin.sensors.audio.pbr_engine.render import (
    modal_energy_batch as batch,
)
from sensetwin.sensors.audio.pbr_engine.render.modal_energy_objects import (
    OwnerMap, _audit_groups, grouped_bank_drives,
)


def _segments(gap=0, overlap=False):
    first = np.array([[0.02] * 12 + [0.0] * 8])
    second = np.array([[0.0] * 4 + [-0.01] * 16])
    start = first.shape[1] - 4 if overlap else first.shape[1] + gap
    return [(7, first), (7 + start, second)]


def _dense(bank, segments):
    first = min(start for start, _drive in segments)
    last = max(start + drive.shape[1] for start, drive in segments)
    drive = np.zeros((len(bank.frequency_hz), last - first))
    for start, local in segments:
        offset = start - first
        drive[:, offset:offset + local.shape[1]] += local
    return drive


def _assert_parity(actual, expected):
    for field in ("vibration", "input_work", "radiated", "loss",
                  "max_work_ratio"):
        assert getattr(actual, field) == pytest.approx(
            getattr(expected, field), rel=1.0e-12, abs=1.0e-12)


@pytest.mark.parametrize("gap", [0, 1, 97, 5000])
def test_sparse_matches_dense_with_and_without_gaps(native_lib, gap):
    bank = _bank()
    segments = _segments(gap=gap)
    drive = _dense(bank, segments)
    allowance = np.linspace(0.0, 0.01, drive.shape[1])
    renderer = _renderer(native_lib)
    expected = modal_energy.audit_bank(renderer, bank, drive, allowance)
    sparse = batch.sparse_drive(bank, segments)
    actual = batch.run_audits(
        renderer, ((bank, sparse, allowance, 7, None),))[0][0]
    _assert_parity(actual, expected)
    assert actual.samples == (sum(sparse.lengths)
                              + modal_energy.decay_tail_samples(bank))


def test_internal_zero_runs_become_sparse_intervals(native_lib):
    bank = _bank()
    drive = np.array([[0.01, 0.02, 0.0, 0.0, -0.01, 0.03]])
    sparse = batch.sparse_drive(bank, [(11, drive)])
    np.testing.assert_array_equal(sparse.offsets, [11, 15])
    np.testing.assert_array_equal(sparse.lengths, [2, 2])
    renderer = _renderer(native_lib)
    actual = batch.run_audits(
        renderer, ((bank, sparse, None, 0, None),))[0][0]
    expected = modal_energy.audit_bank(renderer, bank, drive)
    _assert_parity(actual, expected)


def test_shared_bank_overlaps_are_summed_before_state_handoff(native_lib):
    bank = _bank()
    identity = object()
    segments = _segments(gap=31, overlap=True)
    plans = tuple(SimpleNamespace(
        owner="A", members=("A",), identity=identity, bank=bank,
        drive=drive, start=start) for start, drive in segments)
    sources = (SimpleNamespace(banks=plans),)
    groups = tuple(grouped_bank_drives(sources, OwnerMap(sources)).items())
    actual = _audit_groups(_renderer(native_lib), groups)[0][0]
    expected = modal_energy.audit_bank(
        _renderer(native_lib), bank, _dense(bank, segments))
    _assert_parity(actual, expected)
    assert len(groups) == 1
    assert len(groups[0][1][2]) == 2


def test_gap_handoff_is_not_independent_zero_state_restart(native_lib):
    bank = _bank()
    segments = _segments(gap=5000)
    renderer = _renderer(native_lib)
    sparse = batch.sparse_drive(bank, segments)
    continuous = batch.run_audits(
        renderer, ((bank, sparse, None, 0, None),))[0][0]
    first_drive = batch.sparse_drive(bank, [segments[0]])
    first = batch.run_audits(
        renderer, ((bank, first_drive, None, 0, None),))[0][0]
    local = batch.sparse_drive(bank, [segments[1]])
    restarted = batch.run_audits(
        renderer, ((bank, local, None, 0, None),))[0][0]
    assert continuous.input_work != pytest.approx(
        first.input_work + restarted.input_work,
        rel=1.0e-12, abs=1.0e-15)


def test_sparse_allocation_and_scan_count_exclude_gap(native_lib):
    bank = _bank()
    segments = _segments(gap=9000)
    shapes = []
    original = np.zeros

    def spy(shape, *args, **kwargs):
        shapes.append(shape)
        return original(shape, *args, **kwargs)

    with patch.object(batch.np, "zeros", side_effect=spy):
        sparse = batch.sparse_drive(bank, segments)
        request = batch._prepare_sparse_summary(bank, sparse, None, 0)
    active = sum(sparse.lengths)
    assert request.samples == active + modal_energy.decay_tail_samples(bank)
    assert request.job.kind == abi.PbrJobKind.FORCED_SPARSE_SUMMARY
    payload = request.job.data.forced_sparse_summary
    assert isinstance(payload, abi.PbrForcedSparseSummaryJob)
    assert not payload.initial_q and not payload.initial_v
    assert len(request.job._owners) == 7
    assert sparse.tracks.shape[1] == active
    assert (1, 9020) not in shapes
    matrices = [size for size in shapes if isinstance(size, tuple)]
    assert max(matrices) == (1, int(max(sparse.lengths)))


def test_sparse_batch_failure_publishes_no_summary(native_lib):
    bank = _bank()
    sparse = batch.sparse_drive(bank, _segments(gap=100))
    first = batch._sparse_request(bank, sparse, None, 10)
    bad = batch.SparseDrive(sparse.offsets, sparse.lengths,
                            sparse.tracks.copy())
    bad.tracks[0, 0] = np.nan
    second = batch._sparse_request(bank, bad, None, 10)
    first.summary.fill(7.0)
    second.summary.fill(8.0)
    with pytest.raises(RuntimeError, match="code -2"):
        _renderer(native_lib).native_batch.run([first.job, second.job])
    np.testing.assert_array_equal(first.summary, 7.0)
    np.testing.assert_array_equal(second.summary, 8.0)
