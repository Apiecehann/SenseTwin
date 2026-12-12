"""Impact pulse-drive audits for the object-level energy contract."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .modal_energy import ModalEnergyError, _accumulate, _metadata
from .modal_energy_batch import run_audits
from .modal_energy_impact_direct import _direct_audits_many
from .modal_energy_impact_drives import (
    _checkpoint_samples, _event_onset, _forcing_clusters,
    _global_impact_groups, _pulse_drive, _pulse_extent, _pulse_span,
)
from .modal_energy_objects import OwnerMap, _segment_drive


@dataclass
class _ModalRecord:
    prepared: object
    work: dict[str, dict[int, float]] = field(default_factory=dict)
    event_owners: dict[int, set[str]] = field(default_factory=dict)
    owners: dict = field(default_factory=dict)


def audit_impact(renderer, prepared, n_samples: int, owners=None) -> dict:
    """Compatibility wrapper for one prepared impact."""
    return audit_impacts(renderer, (prepared,), n_samples, owners)


def audit_impacts(renderer, prepared_items, n_samples: int,
                  owners=None) -> dict:
    """Audit all intervals' modal drives and combined direct radiation."""
    prepared_items = tuple(prepared_items)
    owners = owners or OwnerMap(())
    cutoffs = _checkpoint_samples(prepared_items, n_samples)
    totals, shared_work = {}, {}
    records = [_ModalRecord(item, work=shared_work) for item in prepared_items]
    groups = _global_impact_groups(prepared_items, owners)
    for record in records:
        _register_events(record, owners)
        _validate_events(record.prepared)
    _audit_modal_groups(renderer, groups, cutoffs, totals, shared_work)
    direct = _direct_audits_many(renderer, prepared_items, n_samples, owners)
    for _start, _entries, owner, audit, _energy in direct:
        _accumulate(totals, owner, audit)
    _require_global_clusters(records, direct, n_samples)
    return _metadata(totals, {})


def _audit_modal_groups(renderer, groups, cutoffs, totals, work_by_owner):
    groups = tuple(groups)
    specs = [_group_spec(bank, segments, cutoffs)
             for _owner, bank, segments in groups]
    results = run_audits(renderer, specs)
    for (owner, _bank, _segments), (audit, work) in zip(groups, results):
        _accumulate(totals, owner, audit)
        _record_work(work_by_owner, owner, cutoffs, work)


def _register_events(record, owners):
    groups = zip(record.prepared.plan.groups, record.prepared.banks)
    for compiled, bank in groups:
        _register_group_events(record, compiled, bank, owners)


def _register_group_events(record, compiled, bank, owners):
    members = tuple(member.id for member in compiled.group.members)
    owners.register(members)
    owner = owners.label(members)
    for event, pickup in enumerate(bank.per_event_pickup_gains):
        if np.any(pickup != 0.0):
            record.event_owners.setdefault(event, set()).add(owner)


def _audit_group(renderer, owner, bank, segments, cutoffs, totals,
                 work_by_owner):
    _audit_modal_groups(
        renderer, ((owner, bank, segments),), cutoffs, totals, work_by_owner)


def _group_spec(bank, segments, cutoffs):
    start = min(start for _index, start, _drive in segments)
    local = [(start, drive) for _index, start, drive in segments]
    drive = _segment_drive(bank, local)
    points = np.clip(np.asarray(cutoffs) - start, 0, drive.shape[1])
    return bank, drive, None, 0, points


def _record_work(work_by_owner, owner, cutoffs, work):
    values = work_by_owner.setdefault(owner, dict.fromkeys(cutoffs, 0.0))
    for cutoff, value in zip(cutoffs, work):
        values[cutoff] += float(value)


def _require_global_clusters(records, direct, n_samples: int) -> None:
    prepared = tuple(record.prepared for record in records)
    clusters = _forcing_clusters(prepared, n_samples)
    clusters = _merge_direct_clusters(clusters, direct)
    debits = [{} for _cluster in clusters]
    for row in direct:
        _debit_direct(row, clusters, debits)
    for cluster, debit in zip(clusters, debits):
        entries, start, stop = cluster
        _require_global_cluster(records, entries, start, stop, debit)


def _merge_direct_clusters(clusters, direct):
    parents = list(range(len(clusters)))
    for row in direct:
        _link_direct_row(parents, row[1], clusters)
    grouped = {}
    for index, cluster in enumerate(clusters):
        grouped.setdefault(_root(parents, index), []).append(cluster)
    return tuple(_merge_cluster(group) for group in grouped.values())


def _link_direct_row(parents, entries, clusters):
    identities = set(entries)
    matches = [index for index, cluster in enumerate(clusters)
               if identities.intersection(cluster[0])]
    if not matches:
        return
    root = _root(parents, matches[0])
    for index in matches[1:]:
        parents[_root(parents, index)] = root


def _root(parents, index):
    while parents[index] != index:
        parents[index] = parents[parents[index]]
        index = parents[index]
    return index


def _merge_cluster(group):
    entries = tuple(entry for cluster in group for entry in cluster[0])
    start = min(cluster[1] for cluster in group)
    stop = max(cluster[2] for cluster in group)
    return entries, start, stop


def _debit_direct(row, clusters, debits):
    _start, entries, owner, _audit, energy = row
    identities = set(entries)
    matches = [index for index, cluster in enumerate(clusters)
               if identities.intersection(cluster[0])]
    if matches:
        debit = debits[matches[0]]
        debit[owner] = debit.get(owner, 0.0) + energy


def _require_global_cluster(records, entries, start, stop, direct_energy):
    owners = {owner for index, event in entries
              for owner in records[index].event_owners.get(event, ())}
    owners.update(direct_energy)
    allowance = sum(_event_energy(records[index].prepared, event)
                    for index, event in entries)
    used_by_owner = {}
    for owner in owners:
        used = _modal_cluster_work(records, entries, start, stop, owner)
        used += direct_energy.get(owner, 0.0)
        _require_finite_cluster(used)
        used_by_owner[owner] = used
    _require_cluster_work(sum(max(used, 0.0)
                              for used in used_by_owner.values()), allowance)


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


def _event_energy(prepared, event: int) -> float:
    declared = getattr(prepared.plan.events[event], "energy_j", None)
    return (float(declared) if declared is not None
            else _compiled_contact_energy(prepared.impact.contacts[event]))


def _compiled_contact_energy(contact) -> float:
    """Recover work-normalized event energy from compiled kinematics."""
    mass = float(getattr(contact, "mass_eff_kg", np.nan))
    speed = float(getattr(contact, "velocity_m_s", np.nan))
    if mass <= 0.0 or speed < 0.0 or not np.all(np.isfinite((mass, speed))):
        raise ModalEnergyError("Direct contact energy has invalid kinematics")
    return 0.5 * mass * speed ** 2


def _modal_cluster_work(records, entries, start, stop, owner) -> float:
    record = records[entries[0][0]]
    extents = [_pulse_extent(records[index].prepared.pulses[event],
                             _event_onset(records[index].prepared, event),
                             records[index].prepared.n)
               for index, event in entries]
    first = max(start, min(item[0] for item in extents))
    last = min(stop, max(item[1] for item in extents))
    if last <= first:
        return 0.0
    return record.work[owner][last] - record.work[owner][first]


def _validate_events(prepared) -> None:
    events = prepared.plan.events
    if events and len(events) != len(prepared.impact.contacts):
        raise ModalEnergyError("Impact event and contact counts differ")
