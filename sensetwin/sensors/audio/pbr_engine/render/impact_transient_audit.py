"""Reserve modal radiation before calibrating direct impact transients."""
from __future__ import annotations

from dataclasses import replace
import math

import numpy as np

from ..core.constants import SR
from .impact_transient import _FULL_FIELD_SCALE, _add_source
from .modal_energy import ModalEnergyError


def calibrate_transients(prepared_items, modal_totals, owners):
    """Replace each measured direct plan with its reserved-budget pulse."""
    budgets = _reservation_budgets(prepared_items, modal_totals, owners)
    updated = []
    for prepared_index, prepared in enumerate(prepared_items):
        transient = getattr(prepared, "direct_transient", None)
        if transient is None:
            updated.append(prepared)
            continue
        reserved = [budgets.get((prepared_index, index), 0.0)
                    for index in range(len(transient.events))]
        calibrated = transient.calibrate(reserved)
        object.__setattr__(prepared, "direct_transient", calibrated)
        updated.append(prepared)
    _calibrate_overlaps(updated, owners)
    return tuple(updated)


def _calibrate_overlaps(prepared_items, owners):
    groups = {}
    for index, prepared in enumerate(prepared_items):
        _group_prepared_overlaps(prepared, index, groups, owners)
    _attenuate_groups(groups)


def _attenuate_groups(groups):
    for entries in groups.values():
        ordered = sorted(entries, key=lambda row: row[0])
        for cluster in _overlap_clusters(ordered):
            _attenuate_cluster(cluster)


def _group_prepared_overlaps(prepared, prepared_index, groups, owners):
    transient = getattr(prepared, "direct_transient", None)
    if transient is None:
        return
    for index, event in enumerate(transient.events):
        stable = _stable_owner(prepared, index, owners)
        key = _overlap_key(prepared, prepared_index, index, stable)
        onset = round(event.source.time_s * SR)
        groups.setdefault(key, []).append((
            onset, onset + event.samples, prepared, index, event))


def _overlap_key(prepared, prepared_index, index, stable):
    data = prepared.plan.events[index]
    contact = getattr(data, "contact", data)
    identity = getattr(contact, "collision_id", None)
    pool = (("collision", identity) if identity
            else ("event", prepared_index, index))
    return stable, pool


def _overlap_clusters(entries):
    clusters = []
    for entry in entries:
        if clusters and entry[0] < clusters[-1][1]:
            old, stop = clusters[-1]
            old.append(entry)
            clusters[-1] = (old, max(stop, entry[1]))
        else:
            clusters.append(([entry], entry[1]))
    return clusters


def _attenuate_cluster(cluster):
    entries, stop = cluster
    budget = sum(entry[4].radiated_j for entry in entries)
    if budget <= 0.0:
        return
    measured = _cluster_energy(entries, stop)
    if measured <= budget:
        return
    _scale_cluster(entries, math.sqrt(budget / measured))


def _cluster_energy(entries, stop):
    start = entries[0][0]
    audio = np.zeros(stop - start, dtype=np.float64)
    for onset, _end, _prepared, _index, event in entries:
        _add_source(audio, event.pressure, event.source.time_s, start)
    return float(np.sum(audio ** 2) * _FULL_FIELD_SCALE)


def _scale_cluster(entries, factor):
    factor *= 1.0 - 8.0 * np.finfo(float).eps
    for _onset, _end, prepared, index, event in entries:
        pressure = event.pressure * factor
        radiated = float(np.sum(pressure ** 2) * _FULL_FIELD_SCALE)
        events = list(prepared.direct_transient.events)
        events[index] = replace(event, pressure=pressure, radiated_j=radiated)
        object.__setattr__(prepared, "direct_transient", replace(
            prepared.direct_transient, events=tuple(events)))


def _reservation_budgets(prepared_items, modal_totals, owners):
    groups = _reservation_groups(prepared_items, owners)
    budgets = {}
    for owner, entries in groups.items():
        _allocate_owner_reservations(budgets, owner, entries, modal_totals)
    return budgets


def _reservation_groups(prepared_items, owners):
    groups = {}
    for prepared_index, prepared in enumerate(prepared_items):
        _append_reservation_entries(
            prepared_index, prepared, groups, owners)
    return groups


def _append_reservation_entries(prepared_index, prepared, groups, owners):
    transient = getattr(prepared, "direct_transient", None)
    if transient is None:
        return
    for event_index, event in enumerate(transient.events):
        _append_reservation_entry(
            prepared_index, prepared, event_index, event, groups, owners)


def _append_reservation_entry(prepared_index, prepared, event_index, event,
                              groups, owners):
    if not _event_has_modal(prepared, event_index):
        return
    owner = _stable_owner(prepared, event_index, owners)
    groups.setdefault(owner, []).append((
        prepared_index, event_index, event.source.energy_j))


def _event_has_modal(prepared, event):
    return any(np.any(bank.per_event_pickup_gains[event] != 0.0)
               for bank in prepared.banks)


def _allocate_owner_reservations(budgets, owner, entries, modal_totals):
    remaining_energy = math.fsum(entry[2] for entry in entries)
    remaining_budget = _modal_radiated(modal_totals, owner)
    for prepared_index, event_index, energy in entries:
        reserved = _event_reservation(energy, remaining_energy,
                                      remaining_budget)
        budgets[(prepared_index, event_index)] = reserved
        remaining_energy = max(0.0, remaining_energy - energy)
        remaining_budget = max(0.0, remaining_budget - reserved)


def _event_reservation(energy, remaining_energy, remaining_budget):
    if energy <= 0.0 or remaining_energy <= 0.0:
        return 0.0
    return min(energy, remaining_budget * energy / remaining_energy)


def _stable_owner(prepared, event, owners):
    from .modal_energy_impact_direct import _direct_owner

    owner = _direct_owner(prepared.plan.events[event], owners)
    return owners.stable_label(owner.split("|"))


def transient_ledger(prepared_items, direct_rows, modal_totals, owners):
    """Expose modal/direct radiation separately and enforce their joint cap."""
    rows = _direct_ledger_rows(direct_rows, modal_totals, owners)
    _event_rows(prepared_items, rows, owners, modal_totals)
    for row in rows.values():
        _require_cap(row)
        energy = row["event_energy_j"]
        if energy > 0.0:
            row["direct_efficiency"] = row["direct_radiated_j"] / energy
            total = row["modal_reserved_j"] + row["direct_radiated_j"]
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
    return float(audit.radiated) if audit is not None else 0.0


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
    total = row["modal_reserved_j"] + row["direct_radiated_j"]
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
