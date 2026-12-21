"""Local coherent direct-impact energy debits for object ledgers."""
from __future__ import annotations

import numpy as np

from ..core.constants import AIR_IMPEDANCE, SR
from ..physics.group.components import object_of
from .modal_energy import ModalEnergyAudit, ModalEnergyError, _finite
from .modal_energy_objects import OwnerMap


def _direct_audits_many(renderer, prepared_items, n_samples: int, owners,
                        records=None):
    """Debit each owner's coherent self energy within overlap clusters."""
    prepared_items = tuple(prepared_items)
    clusters = _direct_overlap_clusters(prepared_items, n_samples, records)
    rows = []
    for start, stop, entries in clusters:
        grouped = _cluster_owner_entries(prepared_items, entries, owners,
                                         records)
        for owner, owner_entries in grouped.items():
            rows.append(_owner_direct_row(renderer, prepared_items, start,
                                          stop, owner, owner_entries))
    return tuple(rows)


def _owner_direct_row(renderer, prepared_items, start, stop, owner, entries):
    audio = _direct_cluster_audio(renderer, prepared_items, start, stop,
                                  entries)
    total = float(np.sum(4.0 * np.pi * audio ** 2 /
                         (AIR_IMPEDANCE * SR)))
    audit = ModalEnergyAudit(
        input_work=total, radiated=total, max_work=total,
        max_radiated=total, samples=len(audio))
    _finite(audit)
    return start, entries, owner, audit, total


def _direct_overlap_clusters(prepared_items, n_samples, records=None):
    spans = _direct_event_spans(prepared_items, n_samples, records)
    grouped = {}
    for start, stop, entry in spans:
        grouped.setdefault(_direct_pool(prepared_items, entry), []).append(
            (start, stop, entry))
    clusters = [_pool_clusters(rows) for rows in grouped.values()]
    return tuple(cluster for group in clusters for cluster in group)


def _direct_pool(prepared_items, entry):
    index, event = entry
    compiled = prepared_items[index].impact.contacts[event]
    if getattr(compiled, "measured_load", None) is not None:
        return "prescribed", index, event
    data = prepared_items[index].plan.events[event]
    contact = getattr(data, "contact", data)
    identity = getattr(contact, "collision_id", None)
    return ("collision", identity) if identity else ("event", index, event)


def _pool_clusters(spans):
    clusters = []
    for start, stop, entry in sorted(spans):
        if clusters and start < clusters[-1][2]:
            old_entries, old_start, old_stop = clusters[-1]
            clusters[-1] = (old_entries + (entry,), old_start,
                            max(old_stop, stop))
        else:
            clusters.append(((entry,), start, stop))
    return tuple((start, stop, entries)
                 for entries, start, stop in clusters)


def _direct_event_spans(prepared_items, n_samples, records=None):
    spans = []
    for prepared_index, prepared in enumerate(prepared_items):
        spans.extend(_prepared_spans(prepared_index, prepared, n_samples,
                                     records))
    return sorted(spans)


def _prepared_spans(prepared_index, prepared, n_samples, records=None):
    spans = []
    valid = _valid_event_ids(records, prepared_index)
    for event in _valid_radiating_events(prepared, valid):
        start = _event_onset(prepared, event)
        stop = _event_end(prepared, event, n_samples)
        if stop > start:
            spans.append((start, stop, (prepared_index, event)))
    return spans


def _valid_event_ids(records, index):
    return None if records is None else records[index].valid


def _valid_radiating_events(prepared, valid):
    yield from _radiating_events(prepared, valid)


def _direct_cluster_audio(renderer, prepared_items, start, stop, entries):
    """Integrate the emitted tracks directly at their exact sample offsets."""
    audio = np.zeros(stop - start, dtype=np.float64)
    for index, event in entries:
        prepared = prepared_items[index]
        offset = _event_onset(prepared, event) - start
        _add_sources(audio, offset, _sources(prepared, event))
    return audio


def _add_sources(audio, offset, sources):
    for source in sources:
        size = min(len(source), len(audio) - offset)
        audio[offset:offset + size] += source[:size]


def _event_end(prepared, event, n_samples):
    onset = _event_onset(prepared, event)
    size = max(map(len, _sources(prepared, event)), default=0)
    return min(n_samples, onset + size)


def _sources(prepared, index):
    transient = getattr(prepared, "direct_transient", None)
    if transient is not None:
        return (transient.events[index].pressure,)
    return next(event.sources for event in prepared.radiation[1]
                if event.event_index == index)


def _radiating_events(prepared, valid=None):
    if not prepared.direct:
        return ()
    if getattr(prepared, "direct_transient", None) is not None:
        return _transient_indices(prepared.direct_transient, valid)
    return tuple(event.event_index for event in prepared.radiation[1]
                 if _is_radiating(prepared, event, valid))


def _transient_indices(transient, valid):
    if valid is not None:
        return tuple(valid)
    return tuple(range(len(transient.events)))


def _is_radiating(prepared, event, valid):
    index = event.event_index
    if valid is not None and index not in valid:
        return False
    if getattr(prepared, "direct_transient", None) is not None:
        return index < len(prepared.direct_transient.events)
    return bool(event.sources)


def _event_onset(prepared, event: int) -> int:
    transient = getattr(prepared, "direct_transient", None)
    if transient is not None:
        return round(transient.events[event].source.time_s * SR)
    contact = prepared.impact.contacts[event]
    return int(np.floor(float(contact.time_s) * SR))


def _cluster_owner_entries(prepared_items, entries, owners: OwnerMap,
                           records=None):
    grouped = {}
    for index, event in entries:
        member = prepared_items[index].plan.events[event]
        owner = _direct_owner(member, owners)
        if records is not None:
            owner = _current_owner(member, records[index], owner)
        grouped.setdefault(owner, []).append((index, event))
    return {owner: tuple(group) for owner, group in grouped.items()}


def _current_owner(data, record, fallback):
    member = object_of(getattr(data, "contact", data).port_b)
    return next((owner for owner in record.owners
                 if member in owner.split("|")), fallback)


def _direct_owner(event, owners: OwnerMap) -> str:
    contact = getattr(event, "contact", event)
    reference = getattr(contact, "port_b", None)
    if reference is None:
        raise ModalEnergyError(
            "Direct impact energy requires a declared contact endpoint owner")
    return owners.label((object_of(reference),))
