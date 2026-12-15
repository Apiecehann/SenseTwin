"""Local coherent direct-impact energy debits for object ledgers."""
from __future__ import annotations

from dataclasses import is_dataclass, replace
import math
from types import SimpleNamespace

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
    from .listener import active_listener
    selected = _selected_events(prepared_items, start, stop, entries)
    if not selected:
        return np.zeros(0, dtype=np.float64)
    base = start
    audio = np.zeros(stop - base, dtype=np.float64)
    token = active_listener.set(None)
    try:
        for prepared in prepared_items:
            _apply_prepared(renderer, audio, prepared, selected, base, stop)
    finally:
        active_listener.reset(token)
    return audio[start - base:stop - base]


def _selected_events(prepared_items, start, stop, entries):
    selected = []
    for prepared_index, prepared in enumerate(prepared_items):
        selected.extend(_prepared_selection(prepared_index, prepared, start,
                                            stop, entries))
    return selected


def _prepared_selection(prepared_index, prepared, start, stop, entries):
    return [(prepared, index, _radiation_event(prepared, index))
            for index in _radiating_events(prepared)
            if (prepared_index, index) in entries and _event_overlaps(
                prepared, index, start, stop)]


def _prepared_events(prepared, selected, base, stop):
    return tuple(_shifted_event(event, base, stop)
                 for item, _index, event in selected if item is prepared)


def _apply_prepared(renderer, audio, prepared, selected, base, stop):
    from .rigid.mixin import _apply_radiation_events
    if getattr(prepared, "direct_transient", None) is not None:
        indices = {index for item, index, _event in selected
                   if item is prepared}
        prepared.direct_transient.render_into(audio, base, sorted(indices))
        return
    events = _prepared_events(prepared, selected, base, stop)
    if events:
        plan, _events = prepared.radiation
        _apply_radiation_events(renderer, audio, plan, events)


def _event_overlaps(prepared, event, start, stop):
    onset = _event_onset(prepared, event)
    return onset < stop and _event_end(prepared, event, stop) > start


def _event_end(prepared, event, n_samples):
    onset = _event_onset(prepared, event)
    source_end = _direct_source_end(prepared, event, onset)
    driven = _driven_info(prepared, event)
    if driven is None:
        return min(n_samples, source_end)
    return min(n_samples, max(source_end, _driven_end(driven, onset)))


def _direct_source_end(prepared, event, onset):
    radiation = _radiation_event(prepared, event)
    sources = radiation.sources if radiation is not None else ()
    source_end = onset + max((len(source) for source in sources), default=0)
    transient = getattr(prepared, "direct_transient", None)
    if transient is not None:
        source_end = max(source_end, onset + transient.events[event].samples)
    return source_end


def _driven_end(driven, onset):
    contact, bank, remaining = driven
    start = onset + 48 + round(contact.law.tau_c_s * SR)
    size = math.ceil(max(remaining, 0.0) * SR)
    tail = math.ceil(SR * float(np.max(bank.rt60_s)))
    return start + size + tail


def _driven_info(prepared, event):
    from .rigid.mixin import _residual_drive
    from .rigid.receiver import _receiver
    contact = prepared.impact.contacts[event]
    if (not contact.measured_load or prepared.radiation is None
            or prepared.radiation[0].punch_mass_kg > 0.0):
        return None
    radiation = _radiation_event(prepared, event)
    bank = _receiver(prepared.radiation[0], event)
    residual, remaining = _residual_drive(bank, contact, radiation.force)
    if residual is None:
        return None
    return contact, bank, remaining


def _has_driven_load(prepared, event):
    return _driven_info(prepared, event) is not None


def _radiation_event(prepared, event_index):
    if prepared.radiation is None:
        return None
    return next(event for event in prepared.radiation[1]
                if event.event_index == event_index)


def _radiating_events(prepared, valid=None):
    if not prepared.direct:
        return ()
    if getattr(prepared, "direct_transient", None) is not None:
        return tuple(range(len(prepared.direct_transient.events)))
    return tuple(event.event_index for event in prepared.radiation[1]
                 if _is_radiating(prepared, event, valid))


def _is_radiating(prepared, event, valid):
    index = event.event_index
    if valid is not None and index not in valid:
        return False
    if getattr(prepared, "direct_transient", None) is not None:
        return index < len(prepared.direct_transient.events)
    return bool(len(event.sources) or _has_driven_load(prepared, index))


def _shifted_event(event, base, stop):
    contact = event.contact
    shifted = _shifted(contact, time_s=contact.time_s - base / SR)
    available = max(0, stop - int(np.floor(contact.time_s * SR)))
    sources = tuple(source[:available] for source in event.sources)
    return _shifted(event, contact=shifted, sources=sources)


def _shifted(value, **changes):
    if is_dataclass(value):
        return replace(value, **changes)
    return SimpleNamespace(**(vars(value) | changes))


def _event_onset(prepared, event: int) -> int:
    contact = prepared.impact.contacts[event]
    return int(np.floor(float(contact.time_s) * SR))


def _cluster_owner_entries(prepared_items, entries, owners: OwnerMap,
                           records=None):
    grouped = {}
    for index, event in entries:
        for owner in _event_direct_owners(prepared_items, index, event,
                                          owners, records):
            grouped.setdefault(owner, []).append((index, event))
    return {owner: tuple(group) for owner, group in grouped.items()}


def _event_direct_owners(prepared_items, index, event, owners, records):
    data = prepared_items[index].plan.events[event]
    member = object_of(getattr(data, "contact", data).port_b)
    if records is not None:
        current = tuple(owner for owner in records[index].event_owners.get(
            event, ()) if member in owner.split("|"))
        if current:
            return current
    return (_direct_owner(data, owners),)


def _direct_owner(event, owners: OwnerMap) -> str:
    contact = getattr(event, "contact", event)
    reference = getattr(contact, "port_b", None)
    if reference is None:
        raise ModalEnergyError(
            "Direct impact energy requires a declared contact endpoint owner")
    return owners.label((object_of(reference),))
