"""Prepare and execute ordered native modal-energy audit batches."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..core.constants import SR
from . import modal_energy as energy
from .modal_energy_native import (
    ModalEnergyError, _checked_quad, _finite, _require_balanced, _resistance,
    _summary_audit, empty_audit,
)
from .native_batch import PbrJobKind, make_job
from .rigid.pulse import _native_modes

_SUMMARY_SIZE = 10


@dataclass
class _AuditRequest:
    job: object = None
    summary: np.ndarray | None = None
    work: np.ndarray | None = None
    samples: int = 0
    empty: tuple = (empty_audit(), None)


def run_audits(renderer, specs):
    """Prepare descriptors serially, then execute one ordered native batch."""
    requests = [_prepare_audit(spec) for spec in specs]
    active = [request for request in requests if request.job is not None]
    if active:
        _run_native(renderer, active)
    return [_request_result(request) for request in requests]


def _prepare_audit(spec):
    bank, drive, allowance, start, checkpoints = spec
    if checkpoints is None:
        return _prepare_summary(bank, drive, allowance, start)
    return _prepare_checkpoints(bank, drive, allowance, start, checkpoints)


def _prepare_summary(bank, drive, allowance, start):
    if not len(bank.frequency_hz):
        return _AuditRequest()
    local, limits = energy._audit_window(bank, drive, allowance, start)
    if not local.shape[1]:
        return _AuditRequest()
    return _summary_request(bank, local, limits)


def _prepare_checkpoints(bank, drive, allowance, start, checkpoints):
    energy._require_drive(drive, bank)
    points = energy._checkpoint_values(checkpoints, drive.shape[1])
    local, limits = energy._audit_window(bank, drive, allowance, start)
    if not local.shape[1]:
        empty = (empty_audit(), np.zeros(len(points)))
        return _AuditRequest(empty=empty)
    first = int(np.flatnonzero(np.any(drive != 0.0, axis=0))[0])
    relative = np.ascontiguousarray(
        np.clip(points - first, 0, energy._forcing_length(drive)),
        dtype=np.int32)
    return _checkpoint_request(bank, local, limits, relative)


def _summary_request(bank, local, limits):
    modes = _native_modes(bank)
    summary = np.zeros(_SUMMARY_SIZE, dtype=np.float64)
    job = make_job(
        PbrJobKind.FORCED_SUMMARY, sample_rate=SR,
        modes=modes, n_modes=len(modes), quad=_checked_quad(bank),
        initial_q=None, initial_v=None,
        radiation_resistance=_resistance(bank), forcing_tracks=local,
        allowance_tracks=limits, out_summary=summary, n_samples=local.shape[1])
    return _AuditRequest(job, summary, samples=local.shape[1])


def _checkpoint_request(bank, local, limits, points):
    modes = _native_modes(bank)
    summary = np.zeros(_SUMMARY_SIZE, dtype=np.float64)
    work = np.zeros(len(points), dtype=np.float64)
    job = make_job(
        PbrJobKind.FORCED_CHECKPOINTS, sample_rate=SR,
        modes=modes, n_modes=len(modes), quad=_checked_quad(bank),
        initial_q=None, initial_v=None,
        radiation_resistance=_resistance(bank), forcing_tracks=local,
        allowance_tracks=limits, out_summary=summary, n_samples=local.shape[1],
        checkpoints=points, n_checkpoints=len(points),
        out_checkpoint_work=work)
    return _AuditRequest(job, summary, work, local.shape[1])


def _run_native(renderer, requests):
    try:
        renderer.native_batch.run([request.job for request in requests])
    except (RuntimeError, ValueError, AttributeError) as error:
        raise ModalEnergyError(str(error)) from error


def _request_result(request):
    if request.job is None:
        return request.empty
    audit = _checked_summary(request.summary, request.samples)
    if request.work is None:
        return audit, None
    return audit, _finite_work(request.work)


def _finite_work(work):
    if not np.all(np.isfinite(work)):
        raise ModalEnergyError("Modal work checkpoints must be finite")
    return work


def _checked_summary(summary, samples):
    audit = _summary_audit(summary, samples)
    _finite(audit)
    _require_balanced(audit)
    return audit
