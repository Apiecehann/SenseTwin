"""Audit measured direct radiation without altering its waveform."""
from __future__ import annotations

import math

import numpy as np

from .modal_energy import ModalEnergyError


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
    """Count each event's signed contribution or each checkpoint span once."""
    attributed = [records[i].contributions.get(event, {})
                  for i, event in set(entries)]
    if any(attributed):
        return math.fsum(values.get(owner, 0.) for values in attributed)
    return _checkpoint_work(records, entries, start, stop, owner)


def _checkpoint_work(records, entries, start, stop, owner):
    from .modal_energy_impact_drives import _pulse_extent, _event_onset

    maps = {}
    for index, event in entries:
        record = records[index]
        values = record.work.get(owner, {})
        item = record.prepared
        first, last = _pulse_extent(item.pulses[event],
                                    _event_onset(item, event), item.n)
        spans = maps.setdefault(id(values), (values, []))[1]
        spans.append((max(start, first), min(stop, last)))
    return math.fsum(_span_work(*row) for row in maps.values())


def _span_work(values, spans):
    from .modal_energy_impact_drives import _work_between

    end = 0
    total = 0.
    for first, last in sorted(spans):
        first = max(first, end)
        if last > first:
            total += _work_between(values, first, last)
            end = last
    return total


def calibrate_transients(prepared_items, modal_totals, owners):
    """Retain API compatibility; direct physics is never modal-calibrated."""
    del modal_totals, owners
    return tuple(prepared_items)


def transient_ledger(prepared_items, direct_rows, modal_totals, owners,
                     records=None):
    """Expose modal/direct radiation separately and enforce their joint cap."""
    rows = _direct_ledger_rows(direct_rows, modal_totals, owners)
    _event_rows(prepared_items, rows, owners, modal_totals, records)
    for row in rows.values():
        _check_generated_row(row)
        energy = row["event_energy_j"]
        if energy > 0.0:
            row["direct_efficiency"] = row["direct_radiated_j"] / energy
            total = row["modal_radiated_j"] + row["direct_radiated_j"]
            row["impact_eta"] = total / row["impact_cap_j"]
    return rows


def _check_generated_row(row):
    if row["events"] and not row.get("prescribed"):
        _require_cap(row)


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


def _event_rows(prepared_items, rows, owners, modal_totals, records):
    for index, prepared in enumerate(prepared_items):
        valid = None if records is None else records[index].valid
        _prepared_event_rows(prepared, rows, owners, modal_totals, valid)


def _prepared_event_rows(prepared, rows, owners, modal_totals, valid):
    from .modal_energy_impact_direct import _direct_owner
    from .modal_energy_impact_drives import _event_energy

    transient = getattr(prepared, "direct_transient", None)
    if transient is None:
        return
    indices = _selected_events(transient, valid)
    for index in indices:
        owner = _direct_owner(prepared.plan.events[index], owners)
        stable = owners.stable_label(owner.split("|"))
        row = rows.setdefault(stable, _ledger_row(modal_totals, stable))
        energy = _event_energy(prepared, index)
        _append_transient(row, transient.events[index], energy)


def _selected_events(transient, valid):
    return range(len(transient.events)) if valid is None else valid


def _append_transient(row, event, energy):
    row["prescribed"] = row.get("prescribed", False) or event.source.prescribed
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
