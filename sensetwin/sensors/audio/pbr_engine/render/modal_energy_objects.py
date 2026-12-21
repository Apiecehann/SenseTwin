"""Persistent object aggregation for source-level modal energy audits."""
from __future__ import annotations

from dataclasses import replace
import json

import numpy as np

from ..core.constants import SR
from . import shared_work as shared
from .friction_owners import _bank_key, _order
from .friction_windows import local_drive
from .modal_energy import ModalEnergyAudit, ModalEnergyError, _sum_metadata
from .rigid.pulse import _native_modes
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
    """Measure all original loads together before publishing their sum."""
    from .angular_budget import combine, source_reports
    from .friction_batch import render_span

    sources = tuple(sources)
    owners = owners or OwnerMap(sources)
    span = render_span.get() or (0, n_samples)
    mixed = combine(sources)
    groups, work = _loads(sources)
    totals = _measure(renderer, groups, span, work, owners)
    details = source_reports(sources, work, span)
    return mixed, {"modal_energy": totals, "source_energy": details}


def _loads(sources):
    groups, work = {}, {}
    rows = (row for item in sources for row in (item, *item.generated))
    for row in rows:
        work[id(row)] = np.zeros(len(row.power_w))
        for part in row.banks:
            _check_support(row, part)
            groups.setdefault(_bank_key(part), []).append((row, part))
    return groups, work


def _check_support(row, part):
    first = part.start - row.start
    if first < 0 or first + part.drive.shape[1] > len(row.power_w):
        raise ModalEnergyError("Power track does not cover friction drive")


def _measure(renderer, groups, span, work, owners):
    entries = {k: _entry(renderer, k, p) for k, p in groups.items()}
    opening = {k: shared._opening(e.modes, e.initial)
               for k, e in entries.items()}
    totals = dict.fromkeys(entries, ModalEnergyAudit())
    # Bound workspace across all banks to 2^19 source-mode sample pairs.
    size = sum(max(1, len(e.modes)) * len(groups[k])
               for k, e in entries.items())
    width = max(1, 524288 // max(1, size))
    for start in range(*span, width):
        stop = min(start + width, span[1])
        pending = _batch(renderer, entries, groups, start, stop)
        for k, job in pending.items():
            totals[k] += _block(job, groups[k], start, work)
            entries[k] = replace(entries[k], initial=job.terminal)
    return _summaries(entries, owners, opening, totals)


def _summaries(entries, owners, opening, totals):
    result = {}
    for k, e in entries.items():
        label = _label(owners, k)
        row = {**totals[k].metadata(), "opening_energy_j": opening[k],
               "vibration_energy_j": shared._opening(e.modes, e.initial)}
        result[label] = _sum_metadata(result.get(label, {}), row)
    return result


def _label(owners, key):
    label = owners.stable_label(key[1])
    return f"world-{key[2]}/{label}" if key[2] else label


def _entry(renderer, key, parts):
    parts.sort(key=lambda pair: _order(pair[1]))
    bank = parts[0][1].bank
    modes = _native_modes(bank)
    opening = getattr(renderer, "modal_state", {}).get(key)
    if opening is None:
        opening = np.zeros((2, len(modes)))
    return shared.BankInput(modes, bank.radiation_resistance, opening)


def _batch(renderer, entries, groups, start, stop):
    pending = {}
    for key, entry in entries.items():
        drives = _forces(groups[key], key[2], start, stop)
        pending[key] = shared._prepare((key[2], key[0]), entry, drives,
                                       stop - start, SR)
    jobs = [p.job for p in pending.values() if p.job is not None]
    if jobs:
        shared._submit(renderer.native_batch, jobs)
    return pending


def _block(pending, parts, start, work):
    final = shared._claim(pending)
    tracks = pending.rows
    prefixes = tracks[5:].reshape(len(pending.events), 2, tracks.shape[1])
    pairs = zip(pending.events, prefixes, strict=True)
    for event, (normal, friction) in pairs:
        row, _ = parts[event[1]]
        prefix = normal if _normal(row) else friction
        _record(work[id(row)], prefix, start - row.start)
    return ModalEnergyAudit(
        input_work=float(tracks[1, -1]), radiated=final.radiated_j,
        loss=final.loss_j, samples=tracks.shape[1],
        max_residual=float(np.max(np.abs(tracks[4]))))


def _normal(row):
    return getattr(row, "mechanism", None) == "impact"


def _drive(row, force):
    zero = np.zeros_like(force)
    if _normal(row):
        return shared.Drive(force, zero)
    return shared.Drive(zero, force)


def _forces(parts, world, start, stop):
    drives = {}
    for index, (row, part) in enumerate(parts):
        if not _overlaps(part, start, stop):
            continue
        force = local_drive(part.drive, part.start, start, stop)
        force *= part.bank.mass_kg[:, None]
        drives[world, index] = _drive(row, force)
    return drives


def _overlaps(part, start, stop):
    return part.start < stop and start < part.start + part.drive.shape[1]


def _record(values, prefix, offset):
    first = max(0, -offset)
    last = min(len(prefix), len(values) - offset)
    values[first + offset:last + offset] += np.diff(
        prefix, prepend=0.)[first:last]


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
