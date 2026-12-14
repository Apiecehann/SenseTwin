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


@dataclass(frozen=True)
class SparseDrive:
    offsets: np.ndarray
    lengths: np.ndarray
    tracks: np.ndarray


@dataclass
class _AuditRequest:
    job: object = None
    summary: np.ndarray | None = None
    work: np.ndarray | None = None
    samples: int = 0
    empty: tuple = (empty_audit(), None)


def _trim_segments(start, drive):
    active = np.flatnonzero(np.any(drive != 0.0, axis=0))
    if not len(active):
        return ()
    splits = np.flatnonzero(np.diff(active) > 1) + 1
    return tuple(
        (start + int(group[0]),
         np.ascontiguousarray(drive[:, group[0]:group[-1] + 1]))
        for group in np.split(active, splits))


def _starts_group(group, start, end):
    return bool(group) and start > end


def _ordered_segments(segments):
    ordered = []
    for item in segments:
        ordered.extend(_trim_segments(*item))
    return sorted(ordered, key=lambda item: item[0])


def _finish_groups(groups, group):
    if group:
        groups.append(group)
    return groups


def _interval_groups(segments):
    groups = []
    group = []
    end = -1
    for start, drive in _ordered_segments(segments):
        if _starts_group(group, start, end):
            groups.append(group)
            group = []
        group.append((start, drive))
        end = max(end, start + drive.shape[1])
    return _finish_groups(groups, group)


def _merge_group(group):
    first = min(start for start, _drive in group)
    last = max(start + drive.shape[1] for start, drive in group)
    merged = np.zeros((group[0][1].shape[0], last - first))
    for start, drive in group:
        offset = start - first
        merged[:, offset:offset + drive.shape[1]] += drive
    return first, merged


def sparse_drive(bank, segments) -> SparseDrive:
    """Coalesce overlaps while allocating only non-silent intervals."""
    groups = [_merge_group(group) for group in _interval_groups(segments)]
    offsets = np.array([start for start, _drive in groups], dtype=np.int32)
    lengths = np.array([drive.shape[1] for _start, drive in groups],
                       dtype=np.int32)
    tracks = (np.concatenate([drive for _start, drive in groups], axis=1)
              if groups else np.zeros((len(bank.frequency_hz), 0)))
    return SparseDrive(offsets, lengths, np.ascontiguousarray(tracks))


def run_audits(renderer, specs):
    """Prepare descriptors serially, then execute one ordered native batch."""
    requests = [_prepare_audit(spec) for spec in specs]
    active = [request for request in requests if request.job is not None]
    if active:
        _run_native(renderer, active)
    return [_request_result(request) for request in requests]


def _prepare_audit(spec):
    bank, drive, allowance, start, checkpoints = spec
    if isinstance(drive, SparseDrive):
        return _prepare_sparse(bank, drive, allowance, start, checkpoints)
    if checkpoints is None:
        return _prepare_summary(bank, drive, allowance, start)
    return _prepare_checkpoints(bank, drive, allowance, start, checkpoints)


def _prepare_sparse(bank, drive, allowance, start, checkpoints):
    if checkpoints is not None:
        raise ModalEnergyError("Sparse audits do not support checkpoints")
    return _prepare_sparse_summary(bank, drive, allowance, start)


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


def _prepare_sparse_summary(bank, drive, allowance, start):
    if not len(bank.frequency_hz) or not len(drive.offsets):
        return _AuditRequest()
    energy._require_drive(drive.tracks, bank)
    limits = _sparse_allowance(drive, allowance, start)
    tail = energy.decay_tail_samples(bank)
    return _sparse_request(bank, drive, limits, tail)


def _sparse_allowance(drive, allowance, start):
    if allowance is None:
        return None
    first = int(drive.offsets[0]) - start
    last = int(drive.offsets[-1] + drive.lengths[-1]) - start
    values = energy._allowance_values(allowance, first, last)
    return np.ascontiguousarray(np.concatenate([
        values[int(offset) - start:int(offset + length) - start]
        for offset, length in zip(drive.offsets, drive.lengths)
    ]))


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


def _sparse_request(bank, drive, limits, tail):
    modes = _native_modes(bank)
    summary = np.zeros(_SUMMARY_SIZE, dtype=np.float64)
    job = make_job(
        PbrJobKind.FORCED_SPARSE_SUMMARY, sample_rate=SR,
        modes=modes, n_modes=len(modes), quad=_checked_quad(bank),
        initial_q=None, initial_v=None,
        radiation_resistance=_resistance(bank), forcing_tracks=drive.tracks,
        allowance_tracks=limits, interval_offsets=drive.offsets,
        interval_lengths=drive.lengths, out_summary=summary,
        n_intervals=len(drive.offsets), n_drive_samples=drive.tracks.shape[1],
        tail_samples=tail)
    samples = int(np.sum(drive.lengths)) + tail
    return _AuditRequest(job, summary, samples=samples)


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
