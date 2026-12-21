"""Route compatible compiled strikes to the posed friction trajectory."""

from dataclasses import dataclass, replace
from math import fsum

import numpy as np

from . import modal_energy_impacts as strikes
from . import modal_energy_objects as objects
from .angular_budget import combine, source_reports
from .friction_owners import _check_readout, physical_key
from .modal_energy import (
    energy_contribution_totals, merge_energy_metadata, modal_energy_totals,
)


@dataclass(frozen=True)
class _Pulse:
    """A single normal load in the receiving bank's modal coordinates."""

    index: int
    event: int
    key: tuple
    bank: object
    start: int
    drive: np.ndarray
    mechanism = "impact"


def prepare_combined(renderer, sources, impacts, count, owners):
    from .friction_batch import render_span

    span = render_span.get() or (0, count)
    records = strikes._prepare_records(impacts, owners)
    groups, work = objects._loads(sources)
    incomplete = set()
    routed = tuple(_route(record, groups, incomplete) for record in records)
    joint = _joint_groups(groups, routed, work)
    separate = objects._measure(renderer, groups, span, work, owners)
    shared = objects._measure(renderer, joint, span, work, owners)
    normal = _assign_work(records, routed, owners, work)
    details = source_reports(sources, work, span)
    report = strikes._impact_report(renderer, routed, count, owners, records)
    energy = merge_reports(
        {"modal_energy": separate, "source_energy": details}, report)
    if joint:
        _include_shared(energy, shared, normal, work)
    energy["modal_trajectory"] = {
        "shared_owners": sorted(shared),
        "incomplete_owners": sorted(incomplete),
    }
    return combine(sources), routed, energy


def _route(record, groups, incomplete):
    prepared = record.prepared
    pairs = zip(prepared.plan.groups, prepared.banks)
    parts = []
    for i, (compiled, bank) in enumerate(pairs):
        group = compiled.group
        names = (member.id for member in group.members)
        # Unbound compiled strikes belong to the single-world scene.
        key = physical_key(group.id, names, 0, bank)
        parts.extend(_match(record, groups, incomplete, i, key, bank))
    return replace(prepared, joint_drives=tuple(parts))


def _match(record, groups, incomplete, index, key, bank):
    if not _overlapping_owner(groups, key):
        return ()
    if record.diagnostics or not _compatible(groups.get(key), bank):
        incomplete.add("|".join(key[1]))
        return ()
    extents = strikes._record_extents(record)
    return tuple(_pulse(index, event, key, bank, span, record)
                 for event, span in extents.items() if span[1] > span[0])


def _overlapping_owner(groups, key):
    names = set(key[1])
    return any(names.intersection(other[1]) for other in groups)


def _compatible(rows, bank):
    if not rows:
        return False
    posed = rows[0][1].bank
    try:
        source = replace(posed.radiation_source, base=bank.radiation_source)
        _check_readout(posed, replace(bank, radiation_source=source))
    except ValueError:
        return False
    return True


def _pulse(index, event, key, bank, span, record):
    drive = strikes._event_drive(bank, record.prepared, {event: span})
    drive.setflags(write=False)
    return _Pulse(index, event, key, bank, span[0], drive)


def _joint_groups(groups, routed, work):
    keys = set()
    for item in routed:
        for part in item.joint_drives:
            groups[part.key].append((part, part))
            work[id(part)] = np.zeros(part.drive.shape[1])
            keys.add(part.key)
    return {key: groups.pop(key) for key in tuple(groups) if key in keys}


def _assign_work(records, routed, owners, work):
    signed = []
    for record, item in zip(records, routed, strict=True):
        for part in item.joint_drives:
            owner = owners.current_label(part.key[1])
            values = record.contributions.setdefault(part.event, {})
            value = float(np.sum(work.pop(id(part))))
            values[owner] = values.get(owner, 0.) + value
            signed.append(value)
    return fsum(signed)


def _include_shared(energy, shared, normal, work):
    # Only input work can be attributed to individual loads.
    energy.update(merge_energy_metadata(energy, {"modal_energy": shared}))
    energy["impact_input_work_j"] += normal
    energy["friction_input_work_j"] = fsum(
        float(np.sum(row)) for row in work.values())


def merge_reports(energy, impact_metadata):
    friction = modal_energy_totals(energy)
    impact = modal_energy_totals(impact_metadata)
    energy = merge_energy_metadata(energy, impact_metadata)
    energy.update({name: impact_metadata[name]
                   for name in ("impact_direct", "impact_diagnostics",
                                "impact_clusters")
                   if name in impact_metadata})
    energy.update(energy_contribution_totals("friction", friction))
    energy.update(energy_contribution_totals("impact", impact))
    return energy
