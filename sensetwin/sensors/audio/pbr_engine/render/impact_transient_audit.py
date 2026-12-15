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
    updated = []
    for prepared in prepared_items:
        transient = getattr(prepared, "direct_transient", None)
        if transient is None:
            updated.append(prepared)
            continue
        reserved = _reserved_energy(prepared, transient, modal_totals, owners)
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
    from .modal_energy_impact_direct import _direct_owner

    transient = getattr(prepared, "direct_transient", None)
    if transient is None:
        return
    for index, event in enumerate(transient.events):
        owner = _direct_owner(prepared.plan.events[index], owners)
        stable = owners.stable_label(owner.split("|"))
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


def _reserved_energy(prepared, transient, modal_totals, owners):
    reserved = []
    for index, event in enumerate(transient.events):
        modal = _event_modal_radiated(prepared, index, modal_totals, owners)
        reserved.append(min(event.source.energy_j, modal))
    return reserved


def _event_modal_radiated(prepared, event, modal_totals, owners):
    total = 0.0
    for compiled, bank in zip(prepared.plan.groups, prepared.banks):
        total += _bank_modal_radiated(
            compiled, bank, event, modal_totals, owners)
    return total


def _bank_modal_radiated(compiled, bank, event, modal_totals, owners):
    if not np.any(bank.per_event_pickup_gains[event] != 0.0):
        return 0.0
    members = tuple(member.id for member in compiled.group.members)
    owner = owners.label(members)
    return _modal_radiated(modal_totals, owners.stable_label(owner.split("|")))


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
