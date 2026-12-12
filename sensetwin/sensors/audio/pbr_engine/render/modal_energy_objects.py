"""Persistent object aggregation for source-level modal energy audits."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import json
import os

import numpy as np

from ..core.constants import SR
from .modal_energy import (
    ModalEnergyError, _accumulate, _metadata, audit_bank,
    cumulative_allowance, empty_audit,
)


class OwnerMap:
    """Persistent connected-object owners across changing contact groups."""

    def __init__(self, sources):
        self.parent = {}
        for item in sources:
            for bank in item.banks:
                self.register(bank.members or (bank.owner,))

    def register(self, members) -> None:
        for member in members:
            self.parent.setdefault(member, member)
        for member in members[1:]:
            self._union(members[0], member)

    def _find(self, member: str) -> str:
        parent = self.parent[member]
        if parent != member:
            self.parent[member] = self._find(parent)
        return self.parent[member]

    def _union(self, first: str, second: str) -> None:
        left, right = self._find(first), self._find(second)
        if left != right:
            self.parent[right] = left

    def label(self, members) -> str:
        members = tuple(members) or ("unknown",)
        roots = {self._find(member) for member in members
                 if member in self.parent}
        return "|".join(sorted(member for member in self.parent
                               if self._find(member) in roots))


def source_key(item) -> str:
    return json.dumps([item.source.source_id, item.source.segment_id])


def bank_key(bank_plan) -> int:
    identity = bank_plan.identity
    return id(identity) if identity is not None else id(bank_plan.bank)


def grouped_bank_drives(sources, owners: OwnerMap) -> dict:
    """Group sparse drive segments by stable compiled bank identity."""
    groups = {}
    for item in sources:
        for bank in item.banks:
            _group_bank(groups, bank, owners)
    return groups


def _group_bank(groups, bank, owners: OwnerMap) -> None:
    owner = owners.label(bank.members or (bank.owner,))
    key = (owner, bank_key(bank))
    if key not in groups:
        groups[key] = (owner, bank.bank, [])
    groups[key][2].append((bank.start, bank.drive))


def prepare_energy_sources(renderer, sources, n_samples: int,
                            owners=None) -> tuple[tuple, dict]:
    """Fit sources individually, then audit coherent owner aggregates."""
    sources = tuple(sources)
    owners = owners or OwnerMap(sources)
    fitted = _parallel_map(
        lambda item: _fit_source(renderer, item), sources)
    audits = _object_audits(
        renderer, tuple(item for item, _total in fitted), owners)
    details = {source_key(item): {**total.metadata(), "scale": item.scale}
               for item, total in fitted}
    return tuple(item for item, _total in fitted), _metadata(audits, details)


def _audit_workers() -> int:
    raw = os.environ.get("SENSETWIN_ENERGY_AUDIT_WORKERS", "1")
    message = "SENSETWIN_ENERGY_AUDIT_WORKERS must be a positive integer"
    try:
        workers = int(raw)
    except ValueError as exc:
        raise ValueError(message) from exc
    if workers < 1:
        raise ValueError(message)
    return min(workers, 4)


def _parallel_map(function, items):
    workers = _audit_workers()
    if len(items) <= 1 or workers <= 1:
        return list(map(function, items))
    with ThreadPoolExecutor(max_workers=min(workers, len(items))) as executor:
        return list(executor.map(function, items))


def _fit_source(renderer, item):
    total = _source_audit(renderer, item)
    scale = _fit_scale(total.max_work_ratio)
    if scale < 1.0:
        banks = tuple(replace(bank, drive=bank.drive * scale)
                      for bank in item.banks)
        item = replace(item, banks=banks, scale=item.scale * scale)
        total = total.scaled(scale)
    if total.max_work_ratio > 1.0 + 1.0e-12:
        raise ModalEnergyError("Friction source exceeds its work allowance")
    return item, total


def _source_audit(renderer, item):
    work = cumulative_allowance(item)
    groups = grouped_bank_drives((item,), OwnerMap((item,)))
    if _unfunded_traction(item, groups):
        return replace(empty_audit(), max_work_ratio=np.inf)
    audits = [_object_audit(renderer, group, work, item.start)
              for group in groups.items()]
    total = empty_audit()
    for _owner, audit in audits:
        total += audit
    return replace(total, max_work_ratio=_aggregate_work_ratio(
        total, item, [audit for _owner, audit in audits]))


def _unfunded_traction(item, groups) -> bool:
    power = np.asarray(item.power_w, dtype=np.float64)
    for group in groups.values():
        if _group_unfunded(power, group[2], item.start):
            return True
    return False


def _group_unfunded(power, segments, offset):
    for start, drive in segments:
        if _segment_unfunded(power, start, drive, offset):
            return True
    return False


def _segment_unfunded(power, start, drive, offset) -> bool:
    active = np.flatnonzero(np.any(drive != 0.0, axis=0))
    if not len(active):
        return False
    absolute = start - offset + active
    if absolute[0] < 0 or absolute[-1] >= len(power):
        raise ModalEnergyError("Power allowance does not cover forcing")
    return bool(np.any(power[absolute] <= 0.0))


def _aggregate_work_ratio(total, item, audits) -> float:
    allowance = _source_allowance(item)
    if allowance == 0.0:
        return np.inf if total.max_work > 0.0 else 1.0
    excess = sum(max(audit.max_work_ratio - 1.0, 0.0)
                 for audit in audits if audit.samples)
    return max(1.0 + excess, total.input_work / allowance, 1.0)


def _source_allowance(item):
    allowance = float(np.sum(item.power_w)) / SR
    if not np.isfinite(allowance):
        raise ModalEnergyError("Friction work allowance must be finite")
    if allowance < 0.0:
        raise ModalEnergyError("Friction work allowance must be nonnegative")
    return allowance


def _object_audits(renderer, sources, owners):
    """Audit summed mechanical forcing under frozen radiation resistance."""
    groups = grouped_bank_drives(sources, owners)
    audited = _parallel_map(
        lambda group: _object_audit(renderer, group), tuple(groups.items()))
    audits = {}
    for owner, audit in audited:
        _accumulate(audits, owner, audit)
    return audits


def _object_audit(renderer, group, allowance=None, allowance_start=0):
    (owner, _key), (_owner, bank, segments) = group
    drive = _segment_drive(bank, segments)
    first = min((start for start, _drive in segments), default=0)
    offset = first - allowance_start
    return owner, audit_bank(renderer, bank, drive, allowance, offset)


def _segment_drive(bank, segments) -> np.ndarray:
    if not segments:
        return np.zeros((len(bank.frequency_hz), 0))
    first = min(start for start, _drive in segments)
    last = max(start + drive.shape[1] for start, drive in segments)
    drive = np.zeros((len(bank.frequency_hz), last - first))
    for start, local in segments:
        offset = start - first
        width = local.shape[1]
        drive[:, offset:offset + width] += local
    return drive


def _fit_scale(ratio: float) -> float:
    if ratio <= 1.0:
        return 1.0
    return float(np.sqrt(max(0.0, 1.0 / ratio)))
