"""Scalar object-owned modal energy ledgers, independent of microphones."""
from __future__ import annotations

import numpy as np

from ..core.constants import SR
from .modal_energy_native import (
    ModalEnergyAudit, ModalEnergyError, _CHECKPOINT_EXPORT, _ENERGY_EPS,
    _ENERGY_EXPORT,
    _checked_quad, _energy_export, _finite, _require_balanced,
    _require_export_code, _resistance, _summary_audit, empty_audit,
)
from .rigid.pulse import _gain_pointer, _native_modes

_SUMMARY_SIZE = 10
_UNLIMITED = np.finfo(np.float64).max


def audit_bank(renderer, bank, drive: np.ndarray,
               allowance: np.ndarray | None = None,
               allowance_start: int = 0) -> ModalEnergyAudit:
    """Audit only nonzero forcing plus a bounded RT60 decay tail."""
    if not len(bank.frequency_hz):
        return empty_audit()
    local, local_allowance = _audit_window(bank, drive, allowance,
                                           allowance_start)
    if not local.shape[1]:
        return empty_audit()
    return _summarize(renderer, bank, local, local_allowance)


def audit_bank_checkpoints(renderer, bank, drive: np.ndarray,
                           checkpoints, allowance=None, allowance_start=0):
    """Audit once and return signed work at supplied drive sample counts."""
    _require_drive(drive, bank)
    points = _checkpoint_values(checkpoints, drive.shape[1])
    local, limits = _audit_window(bank, drive, allowance, allowance_start)
    if not local.shape[1]:
        return empty_audit(), np.zeros(len(points))
    first = int(np.flatnonzero(np.any(drive != 0.0, axis=0))[0])
    relative = np.ascontiguousarray(
        np.clip(points - first, 0, _forcing_length(drive)), dtype=np.int32)
    export = _energy_export(renderer, checkpoints=True)
    summary = np.zeros(_SUMMARY_SIZE, dtype=np.float64)
    work = np.zeros(len(points), dtype=np.float64)
    code = export(
        _native_modes(bank), len(bank.frequency_hz),
        _gain_pointer(_checked_quad(bank)), None, None,
        _gain_pointer(_resistance(bank)), local,
        limits, SR, _gain_pointer(summary), local.shape[1],
        relative, len(relative), _gain_pointer(work),
    )
    _require_export_code(code)
    audit = _summary_audit(summary, local.shape[1])
    _finite(audit)
    _require_balanced(audit)
    if not np.all(np.isfinite(work)):
        raise ModalEnergyError("Modal work checkpoints must be finite")
    return audit, work


def _checkpoint_values(checkpoints, n_samples):
    points = np.asarray(checkpoints)
    if points.ndim != 1 or points.dtype.kind not in "iu":
        raise ModalEnergyError("Work checkpoints must be a 1D integer array")
    _require_checkpoint_bounds(points, n_samples)
    _require_checkpoint_order(points)
    return points.astype(np.int64, copy=False)


def _require_checkpoint_bounds(points, n_samples):
    if np.any(points < 0) or np.any(points > n_samples):
        raise ModalEnergyError("Work checkpoints lie outside the drive")


def _require_checkpoint_order(points):
    if np.any(np.diff(points) < 0):
        raise ModalEnergyError("Work checkpoints must be nondecreasing")


def _forcing_length(drive):
    active = np.flatnonzero(np.any(drive != 0.0, axis=0))
    return int(active[-1]) + 1 if len(active) else 0


def _summarize(renderer, bank, local, local_allowance) -> ModalEnergyAudit:
    export = _energy_export(renderer)
    summary = np.zeros(_SUMMARY_SIZE, dtype=np.float64)
    code = export(
        _native_modes(bank), len(bank.frequency_hz),
        _gain_pointer(_checked_quad(bank)), None, None,
        _gain_pointer(_resistance(bank)), local,
        local_allowance, SR,
        _gain_pointer(summary), local.shape[1],
    )
    _require_export_code(code)
    audit = _summary_audit(summary, local.shape[1])
    _finite(audit)
    _require_balanced(audit)
    return audit


def _require_drive(drive: np.ndarray, bank=None) -> None:
    if drive.ndim != 2 or not np.all(np.isfinite(drive)):
        raise ModalEnergyError("Forcing tracks must be finite 2D arrays")
    if bank is not None and drive.shape[0] != len(bank.frequency_hz):
        raise ModalEnergyError("Forcing rows must match the modal bank")


def _audit_window(bank, drive, allowance, allowance_start=0):
    _require_drive(drive, bank)
    active = np.flatnonzero(np.any(drive != 0.0, axis=0))
    if not len(active):
        return drive[:, :0], np.zeros(0, dtype=np.float64)
    first, last = int(active[0]), int(active[-1]) + 1
    local = np.zeros((drive.shape[0], last - first + decay_tail_samples(bank)))
    local[:, :last - first] = drive[:, first:last]
    limits = _allowance_window(allowance, first, last, local.shape[1],
                               allowance_start)
    return np.ascontiguousarray(local), np.ascontiguousarray(limits)


def _allowance_window(allowance, first, last, count, offset=0):
    if allowance is None:
        return np.full(count, _UNLIMITED)
    first, last = first - offset, last - offset
    values = _allowance_values(allowance, first, last)
    held = np.full(count, values[last - 1])
    copied = min(last, len(values)) - first
    if copied > 0:
        held[:copied] = values[first:first + copied]
    return held


def _allowance_values(allowance, first, last):
    values = np.asarray(allowance, dtype=np.float64)
    if values.ndim != 1 or not np.all(np.isfinite(values)):
        raise ModalEnergyError("Energy allowance must be a finite 1D track")
    _require_nonnegative(values)
    _require_nondecreasing(values)
    if first < 0 or last > len(values):
        raise ModalEnergyError("Energy allowance does not cover forcing")
    return values


def _require_nonnegative(values):
    if np.any(values < 0.0):
        raise ModalEnergyError("Energy allowance must be nonnegative")


def _require_nondecreasing(values):
    if np.any(np.diff(values) < 0.0):
        raise ModalEnergyError("Energy allowance must be nondecreasing")


def decay_tail_samples(bank) -> int:
    """Two RT60 periods bound residual vibration to roundoff-scale energy."""
    longest = float(np.max(bank.rt60_s, initial=0.0))
    return int(np.ceil(2.0 * longest * SR))


def cumulative_allowance(item, tail: int = 0) -> np.ndarray:
    """Cumulative measured work over the active span, then held constant."""
    power = np.asarray(item.power_w, dtype=np.float64)
    work = np.cumsum(power) / SR
    if tail:
        work = np.pad(work, (0, tail), mode="edge")
    return work


def merge_energy_metadata(left: dict, right: dict) -> dict:
    """Merge object diagnostics without duplicating shared-owner energy."""
    objects = dict(left.get("modal_energy", {}))
    for owner, values in right.get("modal_energy", {}).items():
        objects[owner] = _sum_metadata(objects.get(owner, {}), values)
    return {
        "modal_energy": objects,
        "source_energy": {**left.get("source_energy", {}),
                          **right.get("source_energy", {})},
    }


def _sum_metadata(left: dict, right: dict) -> dict:
    result = dict(left)
    for key, value in right.items():
        if key in {"max_balance_residual_j", "max_work_ratio"}:
            result[key] = max(result.get(key, 0.0), value)
        else:
            result[key] = result.get(key, 0.0) + value
    return result


def _accumulate(owners: dict[str, ModalEnergyAudit], owner: str,
                audit: ModalEnergyAudit) -> None:
    owners[owner] = owners[owner] + audit if owner in owners else audit


def _metadata(owners: dict[str, ModalEnergyAudit], details: dict) -> dict:
    for audit in owners.values():
        _require_owner_balance(audit)
    return {
        "modal_energy": {name: audit.metadata()
                         for name, audit in owners.items()},
        "source_energy": details,
    }


def _require_owner_balance(audit):
    residual = audit.vibration + audit.radiated + audit.loss - audit.input_work
    scale = max(audit.vibration, audit.radiated, audit.loss,
                abs(audit.input_work))
    tolerance = 64.0 * _ENERGY_EPS * max(audit.samples, 1) * scale
    if not np.isfinite(residual) or abs(residual) > tolerance:
        raise ModalEnergyError("Merged owner energy balance exceeds tolerance")
