"""Collision-local impact audits for the object-level energy contract."""
from __future__ import annotations

from dataclasses import dataclass, field
import math

import numpy as np

from ..core.constants import SR
from . import impact_transient_audit as transient_audit
from .modal_energy import ModalEnergyError, _accumulate, _metadata
from .modal_energy_batch import run_audits
from .modal_energy_impact_direct import _direct_audits_many
from .modal_energy_impact_drives import (
    _audit_group, _cluster_allowance, _entry_pool, _event_energy, _event_onset,
    _forcing_clusters, _global_forcing_rows, _pulse_drive, _pulse_extent,
    _pulse_span, _validate_events,
)
from .modal_energy_objects import OwnerMap, _segment_drive

_apply_modal_cap = transient_audit._apply_modal_cap
_modal_cap_factors = transient_audit._modal_cap_factors
_group_cap_factor = transient_audit._group_cap_factor
_positive_cluster_work = transient_audit._positive_cluster_work
_modal_cluster_work = transient_audit._modal_cluster_work
_event_checkpoints = transient_audit.event_checkpoints


@dataclass
class _ModalRecord:
    prepared: object
    work: dict[str, dict[int, float]] = field(default_factory=dict)
    event_owners: dict[int, set[str]] = field(default_factory=dict)
    owners: set = field(default_factory=set)
    valid: dict[int, float] = field(default_factory=dict)
    diagnostics: list = field(default_factory=list)

def audit_impact(renderer, prepared, n_samples: int, owners=None) -> dict:
    """Compatibility wrapper for one prepared impact."""
    return audit_impacts(renderer, (prepared,), n_samples, owners)


def audit_impacts(renderer, prepared_items, n_samples: int,
                  owners=None) -> dict:
    """Audit valid events with collision-local budgets and checkpoints."""
    prepared_items = tuple(prepared_items)
    owners = owners or OwnerMap(())
    records = _prepare_records(prepared_items, owners)
    work, totals = {}, {}
    groups = _impact_groups(prepared_items, records, owners)
    _audit_modal_groups(renderer, groups, records, work, totals, owners)
    for record in records:
        record.work = work
    direct = _direct_audits_many(
        renderer, prepared_items, n_samples, owners, records)
    factors = _modal_cap_factors(groups, records, direct, n_samples)
    if any(factor < 1.0 for factor in factors):
        _apply_modal_cap(renderer, groups, records, work, totals, owners,
                         factors)
        direct = _direct_audits_many(
            renderer, prepared_items, n_samples, owners, records)
    result = _metadata(totals, {})
    result["impact_direct"] = transient_audit.transient_ledger(
        prepared_items, direct, totals, owners)
    for _start, _entries, owner, audit, _energy in direct:
        _accumulate(totals, owners.stable_label(owner.split("|")), audit)
    clusters = _require_physical_clusters(records, direct, n_samples)
    result["impact_clusters"] = clusters
    result["modal_energy"] = _metadata(totals, {})["modal_energy"]
    result["impact_diagnostics"] = transient_audit.impact_diagnostics(records)
    return result


def _prepare_records(prepared_items, owners):
    records = tuple(_ModalRecord(item) for item in prepared_items)
    for record in records:
        _validate_events(record)
        _register_events(record, owners)
    return records


def _impact_groups(prepared_items, records, owners):
    groups = {}
    for index, prepared in enumerate(prepared_items):
        _append_impact_groups(groups, prepared, index,
                              _record_extents(records[index]), owners)
    return tuple(groups.values())


def _append_impact_groups(groups, prepared, index, extents, owners):
    if not extents:
        return
    for compiled, bank in zip(prepared.plan.groups, prepared.banks):
        members = tuple(member.id for member in compiled.group.members)
        owners.register(members)
        owner = owners.current_label(members)
        key = (owner, _bank_identity(bank), _bank_signature(bank))
        _add_impact_group(groups, key, bank, (index, extents))


def _record_extents(record):
    return {event: _pulse_extent(
        record.prepared.pulses[event],
        _event_onset(record.prepared, event), record.prepared.n)
        for event in record.valid}


def _add_impact_group(groups, key, bank, segment):
    if key not in groups:
        groups[key] = (key[0], bank, [])
    groups[key][2].append(segment)


def _bank_identity(bank):
    base = getattr(bank, "radiation_source", None)
    return id(base if base is not None else bank)


def _bank_signature(bank):
    resistance = getattr(bank, "radiation_resistance", np.zeros(0))
    arrays = (bank.frequency_hz, bank.mass_kg, bank.rt60_s,
              bank.radiation_gain.real, bank.radiation_gain.imag, resistance)
    return tuple(float(value) for array in arrays for value in array)


def _register_events(record, owners):
    groups = zip(record.prepared.plan.groups, record.prepared.banks)
    for compiled, bank in groups:
        _register_group_events(record, compiled, bank, owners)


def _register_group_events(record, compiled, bank, owners):
    members = tuple(member.id for member in compiled.group.members)
    owners.register(members)
    owner = owners.label(members)
    record.owners.add(owner)
    for event in record.valid:
        if np.any(bank.per_event_pickup_gains[event] != 0.0):
            record.event_owners.setdefault(event, set()).add(owner)


def _audit_modal_groups(renderer, groups, records, work_by_owner, totals=None,
                        owners=None):
    if _legacy_checkpoints(records, totals):
        from .modal_energy_impact_drives import _legacy_audits
        target = transient_audit.legacy_totals(work_by_owner, totals)
        return _legacy_audits(renderer, groups, records, work_by_owner, target)
    specs = [_group_spec(bank, segments, records)
             for _owner, bank, segments in groups]
    results = run_audits(renderer, specs)
    for (owner, bank, segments), (audit, work) in zip(groups, results):
        _store_group_result(owner, bank, segments, records, owners,
                            work_by_owner, totals, audit, work)


def _legacy_checkpoints(records, totals):
    if totals is None:
        return True
    return not records or isinstance(records[0], int)

def _store_group_result(owner, bank, segments, records, owners, work_by_owner,
                        totals, audit, work):
    key = owner if owners is None else owners.stable_label(owner.split("|"))
    _accumulate(totals, key, audit)
    values = work_by_owner.setdefault(owner, {})
    points = _group_checkpoints(bank, segments, records)
    start = _checkpoint_start(segments)
    for point, value in zip(points, work):
        absolute = start + point
        values[absolute] = values.get(absolute, 0.0) + float(value)


def _group_spec(bank, segments, records):
    local = [(min((item[0] for item in extents.values()), default=0),
              _event_drive(bank, records[index].prepared, extents))
             for index, extents in segments]
    drive = _segment_drive(bank, local)
    points = _group_checkpoints(bank, segments, records)
    return bank, drive, None, 0, points


def _event_drive(bank, prepared, extents):
    onset = min((start for start, _stop in extents.values()), default=0)
    width = max((stop - onset for _, stop in extents.values()), default=0)
    drive = np.zeros((len(bank.frequency_hz), width))
    for event, (first, stop) in extents.items():
        pickup = bank.per_event_pickup_gains[event]
        event_onset = _event_onset(prepared, event)
        local = prepared.pulses[
            event, first - event_onset:stop - event_onset]
        offset = first - onset
        drive[:, offset:offset + len(local)] += pickup[:, None] * local
    drive /= bank.mass_kg[:, None]
    return drive


def _checkpoint_start(segments):
    return min((item[0] for _index, extents in segments
                for item in extents.values()), default=0)


def _group_checkpoints(bank, segments, records):
    start = _checkpoint_start(segments)
    points = {0}
    for _index, extents in segments:
        points.update(_event_checkpoints(bank, extents, start))
    return tuple(sorted(points))


def _require_physical_clusters(records, direct, n_samples):
    clusters = _physical_clusters(records, n_samples, direct)
    debits = [{} for _cluster in clusters]
    for row in direct:
        _debit_direct(row, clusters, debits, records)
    summary = transient_audit.cluster_summary()
    for cluster, debit in zip(clusters, debits):
        entries, start, stop, _pools = cluster
        summary = transient_audit.accumulate_cluster_summary(
            summary, records, entries, start, stop, debit)
        _require_global_cluster(records, entries, start, stop, debit)
    return summary


_require_global_clusters = _require_physical_clusters


def _physical_clusters(records, n_samples, direct=()):
    indexed = tuple(enumerate(record.prepared for record in records))
    rows = _global_forcing_rows(indexed, n_samples, records)
    clusters = [(entries, start, stop,
                 {_entry_pool(records, entry) for entry in entries})
                for entries, start, stop in rows]
    for start, entries, _owner, _audit, _energy in direct:
        pools = {_entry_pool(records, entry) for entry in entries}
        stop = max(_pulse_extent(records[index].prepared.pulses[event],
                                 _event_onset(records[index].prepared, event),
                                 records[index].prepared.n)[1]
                   for index, event in entries)
        clusters.append((entries, start, stop, pools))
    return _merge_pool_clusters(clusters)


def _merge_pool_clusters(clusters):
    merged = []
    for entries, start, stop, pools in clusters:
        _merge_pool_row(merged, entries, start, stop, pools)
    return tuple((tuple(entries), start, stop, pools)
                 for entries, start, stop, pools in merged)


def _merge_pool_row(merged, entries, start, stop, pools):
    matches = [item for item in merged if item[3].intersection(pools)
               and start < item[2] and item[1] < stop]
    if not matches:
        merged.append([list(entries), start, stop, set(pools)])
        return
    first = matches[0]
    for item in matches[1:]:
        first[0].extend(item[0])
        first[3].update(item[3])
        merged.remove(item)
    first[0].extend(entries)
    first[1], first[2] = min(first[1], start), max(first[2], stop)
    first[3].update(pools)


def _debit_direct(row, clusters, debits, records=None):
    _start, entries, owner, _audit, energy = row
    pools = ({_entry_pool(records, entry) for entry in entries}
             if records is not None else set())
    matches = [index for index, cluster in enumerate(clusters)
               if len(cluster) == 3 or pools.intersection(cluster[3])]
    if matches:
        debit = debits[matches[0]]
        debit[owner] = debit.get(owner, 0.0) + energy

def _require_global_cluster(records, entries, start, stop, direct_energy):
    allowance = _cluster_allowance(records, entries)
    used = _positive_cluster_work(records, entries, start, stop)
    used += math.fsum(max(0.0, value)
                      for value in direct_energy.values())
    _require_finite_cluster(used)
    _require_cluster_work(used, allowance)

def _require_finite_cluster(used):
    if not np.isfinite(used):
        raise ModalEnergyError("Impact cluster has nonfinite energy")


def _require_cluster_work(used, allowance):
    if not np.isfinite(allowance):
        raise ModalEnergyError("Impact cluster has nonfinite energy")
    tolerance = 64.0 * np.finfo(float).eps * max(abs(used), abs(allowance))
    if used > allowance + tolerance:
        raise ModalEnergyError(
            "Impact modal + direct cluster exceeds its work allowance")
