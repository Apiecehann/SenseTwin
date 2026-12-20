"""Persistent object aggregation for source-level modal energy audits."""
from __future__ import annotations

from dataclasses import replace
import json

import numpy as np

from ..core.constants import SR
from .modal_energy import (
    ModalEnergyError, _accumulate, _metadata, cumulative_allowance,
    empty_audit,
)
from .modal_energy_batch import run_audits, sparse_drive


class OwnerMap:
    """Stable ledger identity plus a render-local connectivity snapshot."""

    def __init__(self, sources):
        self.parent = {}
        self.components = []
        for item in sources:
            for bank in item.banks:
                self.register(bank.members or (bank.owner,))

    def register(self, members) -> None:
        members = tuple(members)
        for member in members:
            self.parent.setdefault(member, member)
        self.components.append(members)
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
        """Current render-local component; historical edges are excluded."""
        wanted = set(members)
        connected = set(wanted)
        changed = True
        while changed:
            previous = set(connected)
            for component in self.components:
                connected.update(_connected_members(connected, component))
            changed = connected != previous
        return "|".join(sorted(connected or wanted))

    def current_label(self, members) -> str:
        """One compiled group's current owner snapshot."""
        return "|".join(sorted(set(members) or {"unknown"}))

    def stable_label(self, members) -> str:
        members = tuple(members) or ("unknown",)
        roots = {self._find(member) for member in members
                 if member in self.parent}
        return "|".join(sorted(member for member in self.parent
                               if self._find(member) in roots))


def _connected_members(wanted, component):
    return component if wanted.intersection(component) else ()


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
    owner = owners.current_label(bank.members or (bank.owner,))
    key = (owner, bank_key(bank))
    if key not in groups:
        groups[key] = (owner, bank.bank, [])
    groups[key][2].append((bank.start, bank.drive))


def prepare_energy_sources(renderer, sources, n_samples: int,
                            owners=None) -> tuple[tuple, dict]:
    """Fit sources individually, then audit coherent owner aggregates."""
    sources = tuple(sources)
    owners = owners or OwnerMap(sources)
    fitted = _fit_sources(renderer, sources)
    audits = _object_audits(
        renderer, tuple(item for item, _total in fitted), owners)
    stable = {}
    for key, audit in audits.items():
        _accumulate(stable, owners.stable_label(key.split("|")), audit)
    audits = stable
    details = {source_key(item): {**total.metadata(), "scale": item.scale}
               for item, total in fitted}
    from .angular_budget import shared_work
    items = tuple(item for item, _total in fitted)
    for key, work in shared_work(items).items():
        details[key]["input_work_j"] = work
    return items, _metadata(audits, details)


def _fit_sources(renderer, sources):
    from .angular_budget import combine
    sources = combine(renderer, sources)
    totals = _source_audits(renderer, sources)
    return [_fit_item(item, total) for item, total in zip(sources, totals)]


def _fit_source(renderer, item):
    return _fit_item(item, _source_audit(renderer, item))


def _fit_item(item, total):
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
    return _source_audits(renderer, (item,))[0]


def _source_audits(renderer, sources):
    specs, ordinals, unfunded = _first_round_specs(sources)
    results = run_audits(renderer, specs)
    grouped = _group_source_results(results, ordinals, len(sources))
    return [_unfunded_total() if index in unfunded
            else _source_total(item, grouped[index])
            for index, item in enumerate(sources)]


def _first_round_specs(sources):
    specs, ordinals, unfunded = [], [], set()
    for ordinal, item in enumerate(sources):
        if _append_source_specs(item, ordinal, specs, ordinals):
            unfunded.add(ordinal)
    return specs, ordinals, unfunded


def _append_source_specs(item, ordinal, specs, ordinals):
    allowance = _allowance(item)
    groups = grouped_bank_drives((item,), OwnerMap((item,)))
    if not item.prescribed and _unfunded_traction(item, groups):
        return True
    for group in groups.items():
        specs.append(_group_spec(group, allowance, item.start))
        ordinals.append(ordinal)
    return False


def _allowance(item):
    return None if item.prescribed else cumulative_allowance(item)


def _group_source_results(results, ordinals, count):
    grouped = [[] for _index in range(count)]
    for descriptor, result in enumerate(results):
        grouped[ordinals[descriptor]].append(result[0])
    return grouped


def _unfunded_total():
    return replace(empty_audit(), max_work_ratio=np.inf)


def _source_total(item, audits):
    total = empty_audit()
    for audit in audits:
        total += audit
    if item.prescribed:
        return total
    return replace(total, max_work_ratio=_aggregate_work_ratio(
        total, item, audits))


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
    groups = tuple(grouped_bank_drives(sources, owners).items())
    results = _audit_groups(renderer, groups)
    audits = {}
    for ((owner, _key), _group), result in zip(groups, results):
        _accumulate(audits, owner, result[0])
    return audits


def _audit_groups(renderer, groups):
    specs = [_group_spec(group) for group in groups]
    return run_audits(renderer, specs)


def _group_spec(group, allowance=None, allowance_start=0):
    (_owner, _key), (_owner, bank, segments) = group
    drive = sparse_drive(bank, segments)
    return bank, drive, allowance, allowance_start, None


def _segment_drive(bank, segments) -> np.ndarray:
    """Dense impact-checkpoint adapter retained for ABI compatibility."""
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
