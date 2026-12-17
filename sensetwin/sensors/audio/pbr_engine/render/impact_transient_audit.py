"""Audit measured direct radiation without altering its waveform."""
from __future__ import annotations

import math

import numpy as np

from ..core.constants import SR
from .modal_energy import ModalEnergyError


def _apply_modal_cap(renderer, groups, records, work, totals, owners, factors):
    """Reduce modal drive only; measured direct pressure remains untouched."""
    from . import modal_energy_impacts as impacts

    work.clear()
    totals.clear()
    specs = [_capped_group_spec(bank, segments, records, factor)
             for (_owner, bank, segments), factor in zip(groups, factors)]
    results = impacts.run_audits(renderer, specs)
    for (owner, bank, segments), (audit, values) in zip(groups, results):
        impacts._store_group_result(owner, bank, segments, records, owners,
                                    work, totals, audit, values)


def _capped_group_spec(bank, segments, records, factor):
    from . import modal_energy_impacts as impacts

    _bank, drive, _track, _start, points = impacts._group_spec(
        bank, segments, records)
    return bank, drive * math.sqrt(max(0.0, factor)), None, 0, points


def _modal_cap_factors(groups, records, direct, n_samples):
    """Find the largest uniform modal reduction satisfying every cluster."""
    from . import modal_energy_impacts as impacts

    clusters = impacts._physical_clusters(records, n_samples, direct)
    debits = [{} for _cluster in clusters]
    for row in direct:
        impacts._debit_direct(row, clusters, debits, records)
    by_index = _groups_by_prepared(groups)
    factors = [1.0] * len(groups)
    for cluster, debit in zip(clusters, debits):
        entries = cluster[0]
        relevant = {group for index, _event in entries
                    for group in by_index.get(index, ())}
        if relevant:
            factor = _cluster_cap_factor(records, cluster, debit)
            for group in relevant:
                factors[group] = min(factors[group], factor)
    return tuple(factors)


def _groups_by_prepared(groups):
    by_index = {}
    for group, (_owner, _bank, segments) in enumerate(groups):
        for index, _extents in segments:
            by_index.setdefault(index, []).append(group)
    return by_index


def _cluster_cap_factor(records, cluster, debit):
    from .modal_energy_impact_drives import _cluster_allowance

    entries, start, stop, _pools = cluster
    allowance = _cluster_allowance(records, entries)
    remaining = allowance - math.fsum(debit.values())
    work = _positive_cluster_work(records, entries, start, stop)
    return max(0.0, remaining) / work if work > 0.0 else 1.0


def _group_cap_factor(bank, segments, records, clusters, debits):
    indices = {index for index, _extents in segments}
    factor = 1.0
    for cluster, debit in zip(clusters, debits):
        entries = cluster[0]
        if not any(index in indices for index, _event in entries):
            continue
        factor = min(factor, _cluster_cap_factor(records, cluster, debit))
    return factor


def _positive_cluster_work(records, entries, start, stop):
    owners = {owner for index, event in entries
              for owner in records[index].event_owners.get(event, ())}
    return math.fsum(max(0.0, _modal_cluster_work(
        records, entries, start, stop, owner)) for owner in owners)


def cluster_summary():
    """Allocate fixed-size scalar evidence for collision-cluster caps."""
    return {"count": 0, "allowance_j": 0.0, "modal_work_j": 0.0,
            "direct_self_energy_j": 0.0, "total_work_j": 0.0,
            "max_utilization": 0.0, "cap_ok": True}


def event_checkpoints(bank, extents, start):
    points = set()
    for event, (first, stop) in extents.items():
        if np.any(bank.per_event_pickup_gains[event] != 0.0):
            points.update((first - start, stop - start))
    return points


def accumulate_cluster_summary(summary, records, entries, start, stop,
                               debit):
    """Accumulate cap evidence without retaining cluster/event history."""
    from .modal_energy_impact_drives import _cluster_allowance

    allowance = _cluster_allowance(records, entries)
    modal = _positive_cluster_work(records, entries, start, stop)
    direct = math.fsum(max(0.0, value) for value in debit.values())
    total = modal + direct
    summary["count"] += 1
    for name, value in (("allowance_j", allowance), ("modal_work_j", modal),
                        ("direct_self_energy_j", direct),
                        ("total_work_j", total)):
        summary[name] += value
    ratio = total / allowance if allowance > 0.0 else math.inf
    summary["max_utilization"] = max(summary["max_utilization"], ratio)
    tolerance = 64.0 * np.finfo(float).eps * max(total, allowance)
    summary["cap_ok"] = bool(
        summary["cap_ok"] and total <= allowance + tolerance)
    return summary


def _modal_cluster_work(records, entries, start, stop, owner) -> float:
    """Sum independent work maps once, including later prepared records."""
    from . import modal_energy_impacts as impacts
    from .modal_energy_impact_drives import _work_between

    seen = set()
    total = 0.0
    for index, event in entries:
        values = records[index].work.get(owner, {})
        if id(values) in seen:
            continue
        seen.add(id(values))
        first, last = impacts._pulse_extent(
            records[index].prepared.pulses[event],
            math.floor(records[index].prepared.impact.contacts[
                event].time_s * SR), records[index].prepared.n)
        first, last = max(start, first), min(stop, last)
        if last > first:
            total += _work_between(values, first, last)
    return total


def calibrate_transients(prepared_items, modal_totals, owners):
    """Retain API compatibility; direct physics is never modal-calibrated."""
    del modal_totals, owners
    return tuple(prepared_items)


def transient_ledger(prepared_items, direct_rows, modal_totals, owners):
    """Expose modal/direct radiation separately and enforce their joint cap."""
    rows = _direct_ledger_rows(direct_rows, modal_totals, owners)
    _event_rows(prepared_items, rows, owners, modal_totals)
    for row in rows.values():
        _require_cap(row)
        energy = row["event_energy_j"]
        if energy > 0.0:
            row["direct_efficiency"] = row["direct_radiated_j"] / energy
            total = row["modal_radiated_j"] + row["direct_radiated_j"]
            row["impact_eta"] = total / row["impact_cap_j"]
    return rows


def _direct_ledger_rows(direct_rows, modal_totals, owners):
    rows = {}
    for _start, _entries, owner, audit, _energy in direct_rows:
        stable = owners.stable_label(owner.split("|"))
        row = rows.setdefault(stable, _ledger_row(modal_totals, stable))
        row["direct_radiated_j"] += float(audit.radiated)
    return rows


def _ledger_row(modal_totals, owner):
    return {
        "modal_radiated_j": _modal_radiated(modal_totals, owner),
        "modal_reserved_j": 0.0,
        "direct_radiated_j": 0.0, "event_energy_j": 0.0,
        "impact_cap_j": 0.0, "direct_efficiency": 0.0,
        "impact_eta": 0.0, "events": [],
    }


def _modal_radiated(modal_totals, owner):
    audit = modal_totals.get(owner)
    return max(0.0, float(audit.radiated)) if audit is not None else 0.0


def _event_rows(prepared_items, rows, owners, modal_totals):
    for prepared in prepared_items:
        _prepared_event_rows(prepared, rows, owners, modal_totals)


def _prepared_event_rows(prepared, rows, owners, modal_totals):
    from .modal_energy_impact_direct import _direct_owner
    from .modal_energy_impact_drives import _event_energy

    transient = getattr(prepared, "direct_transient", None)
    if transient is None:
        return
    owner = _direct_owner(prepared.plan.events[0], owners)
    stable = owners.stable_label(owner.split("|"))
    row = rows.setdefault(stable, _ledger_row(modal_totals, stable))
    for index, event in enumerate(transient.events):
        energy = _event_energy(prepared, index)
        row["event_energy_j"] += energy
        row["impact_cap_j"] += energy
        row["modal_reserved_j"] += event.reserved_j
        row["events"].append({
            "energy_j": energy,
            "modal_reserved_j": event.reserved_j,
            "direct_radiated_j": event.radiated_j,
            "direct_efficiency": event.efficiency,
            "samples": event.samples,
        })


def _require_cap(row):
    cap = row["impact_cap_j"]
    total = row["modal_radiated_j"] + row["direct_radiated_j"]
    tolerance = 64.0 * np.finfo(float).eps * max(cap, total)
    if total > cap + tolerance:
        raise ModalEnergyError(
            "Impact modal + direct radiation exceeds event energy")


def impact_diagnostics(records):
    """Flatten invalid-event diagnostics without retaining source history."""
    return [{"prepared_index": index, "event_index": event, "reason": reason}
            for index, record in enumerate(records)
            for event, reason in record.diagnostics]


def legacy_totals(work_by_owner, totals):
    """Retain the legacy checkpoint target selection."""
    return work_by_owner if totals is None else totals
