"""Attribute each strike's signed work on its bank's shared motion."""
from bisect import bisect_right
from dataclasses import replace
import math

import numpy as np

from .angular_budget import _track
from .modal_energy import ModalEnergyError


def generated_clusters(groups, records, direct, n_samples):
    from .modal_energy_impacts import _require_physical_clusters

    internal = [_internal(record) for record in records]
    if groups and _shared(groups, records):
        _set_work(groups, records, internal)
    debits = tuple(row for row in direct if _generated(row[1], internal))
    summary = _require_physical_clusters(internal, debits, n_samples)
    summary["prescribed_count"] = sum(
        len(row.valid) - len(generated.valid)
        for row, generated in zip(records, internal))
    return summary


def _set_work(groups, records, internal):
    for row in internal:
        row.work = {}
    for owner, bank, segments in groups:
        _attribute(owner, bank, segments, records, internal)


def _shared(groups, records):
    # The native checkpoint difference is exact for an isolated pulse.
    if any(r.contributions for r in records):
        return True
    return len(groups) > 1 or sum(len(r.valid) for r in records) > 1


def _internal(record):
    contacts = record.prepared.impact.contacts
    valid = {i: value for i, value in record.valid.items()
             if getattr(contacts[i], "measured_load", None) is None}
    return replace(record, valid=valid, contributions={
        i: dict(values) for i, values in record.contributions.items()})


def _generated(entries, internal):
    return all(event in internal[index].valid for index, event in entries)


def _attribute(owner, bank, segments, records, internal):
    parts = list(_components(bank, segments, records))
    selected = [p for p in parts if p[1] in internal[p[0]].valid]
    if not selected:
        return
    motion = _track(bank, [(p[2], p[3]) for p in parts])
    for index, event, first, drive in selected:
        work = _port_work(bank, motion, first, drive)
        values = internal[index].contributions.setdefault(event, {})
        values[owner] = values.get(owner, 0.) + work


def _components(bank, segments, records):
    for index, extents, *local in segments:
        yield from _pulses(index, extents, local[0] if local else bank,
                           records[index].prepared)


def _pulses(index, extents, bank, prepared):
    from .modal_energy_impacts import _event_drive

    for event, span in extents.items():
        drive = _event_drive(bank, prepared, {event: span})
        if np.any(drive):
            yield index, event, span[0], drive


def _port_work(bank, motion, first, drive):
    starts, displacements = motion
    i = bisect_right(starts, first) - 1
    offset = first - starts[i]
    delta = displacements[i][:, offset:offset + drive.shape[1]]
    work = float(np.einsum('i,ij,ij->', bank.mass_kg, drive, delta))
    if not math.isfinite(work):
        raise ModalEnergyError("Nonfinite impact port work")
    return work
