"""Sparse impact forcing spans and local chronological boundaries."""
from __future__ import annotations

from bisect import bisect_left, bisect_right

import numpy as np

from ..core.constants import SR
from .modal_energy import ModalEnergyError, _accumulate
from .modal_energy_batch import run_audits
from .modal_energy_objects import _segment_drive


def _event_onset(prepared, event: int) -> int:
    contact = prepared.impact.contacts[event]
    return int(np.floor(float(contact.time_s) * SR))


def _pulse_extent(pulse: np.ndarray, onset: int, n_samples: int):
    nonzero = np.flatnonzero(pulse)
    if not len(nonzero):
        return onset, onset
    first = onset + int(nonzero[0])
    stop = min(onset + int(nonzero[-1]) + 1, n_samples)
    return first, stop


def _prepared_extents(prepared, valid=None):
    events = range(len(prepared.impact.contacts)) if valid is None else valid
    return {event: _pulse_extent(prepared.pulses[event],
                                 _event_onset(prepared, event), prepared.n)
            for event in events}


def _pulse_span(bank, extents, prepared):
    extents = _indexed_extents(extents)
    first = min((item[0] for item in extents.values()), default=0)
    last = max((item[1] for item in extents.values()), default=0)
    drive = np.zeros((len(bank.frequency_hz), max(0, last - first)))
    for event, (start, stop) in extents.items():
        if stop > start:
            onset = _event_onset(prepared, event)
            local = prepared.pulses[event, start - onset:stop - onset]
            _add_pulse(drive, 0, bank, bank.per_event_pickup_gains[event],
                       local, 0, stop - start)
    return first, drive


def _indexed_extents(extents):
    if isinstance(extents, dict):
        return extents
    return dict(enumerate(extents))


def _pulse_drive(bank, prepared) -> np.ndarray:
    """Expand a sparse pulse span for focused drive-contract tests."""
    first, sparse = _pulse_span(bank, _prepared_extents(prepared), prepared)
    drive = np.zeros((len(bank.frequency_hz), prepared.n), dtype=np.float64)
    drive[:, first:first + sparse.shape[1]] = sparse
    return drive


def _add_pulse(drive, offset, bank, pickup, pulse, first, stop) -> None:
    weight = pickup / bank.mass_kg
    local = pulse[first:stop]
    drive[:, offset + first:offset + stop] += weight[:, None] * local


def _require_seating(prepared):
    if prepared.seating is not None and not np.allclose(
            prepared.seating, 1.0, rtol=0.0, atol=1.0e-12):
        raise ModalEnergyError(
            "Impact energy audit requires unit seating decay")


def _checkpoint_samples(prepared_items, n_samples):
    samples = {0}
    for _onset, entry in _all_forcing_entries(
            tuple(enumerate(prepared_items)), n_samples):
        samples.update(entry[2:])
    return tuple(sorted(samples))


def _all_forcing_entries(indexed, n_samples):
    for prepared_index, prepared in indexed:
        yield from _prepared_forcing_entries(prepared_index, prepared,
                                             n_samples)


def _forcing_clusters(prepared_items, n_samples: int):
    """Chronological forcing overlap; never an allowance pooling rule."""
    rows = _global_forcing_rows(tuple(enumerate(prepared_items)), n_samples)
    clusters = []
    for entries, start, stop in rows:
        if clusters and start < clusters[-1][2]:
            old_entries, old_start, old_stop = clusters[-1]
            clusters[-1] = (old_entries + entries, old_start,
                            max(old_stop, stop))
        else:
            clusters.append((entries, start, stop))
    return clusters


def _global_forcing_rows(indexed_items, n_samples: int, records=None) -> list:
    groups = {}
    for prepared_index, prepared in indexed_items:
        valid = _valid_events(records, prepared_index)
        for onset, entry in _prepared_forcing_entries(
                prepared_index, prepared, n_samples, valid):
            key = _forcing_key(records, onset, entry)
            groups.setdefault(key, []).append(entry)
    rows = [_forcing_row(entries) for entries in groups.values()]
    rows.sort(key=lambda row: row[1])
    return rows


def _forcing_key(records, onset, entry):
    if records is None:
        return onset
    return onset, _entry_pool(records, entry[:2])


def _valid_events(records, index):
    return None if records is None else records[index].valid


def _prepared_forcing_entries(prepared_index, prepared, n_samples: int,
                              valid=None):
    events = range(len(prepared.impact.contacts)) if valid is None else valid
    for event_index in events:
        contact = prepared.impact.contacts[event_index]
        onset = int(np.floor(float(contact.time_s) * SR))
        first, stop = _pulse_extent(prepared.pulses[event_index],
                                    onset, n_samples)
        yield onset, (prepared_index, event_index, first, stop)


def _forcing_row(entries):
    start = min(item[2] for item in entries)
    stop = max(item[3] for item in entries)
    identities = tuple((item[0], item[1]) for item in entries)
    return identities, start, stop


def _entry_pool(records, entry):
    index, event = entry
    data = records[index].prepared.plan.events[event]
    contact = getattr(data, "contact", data)
    value = getattr(contact, "collision_id", None)
    return ("collision", value) if value else ("event", index, event)


def _cluster_allowance(records, entries):
    pools = {}
    for index, event in entries:
        pool = _entry_pool(records, (index, event))
        energy = records[index].valid.get(event, _event_energy(
            records[index].prepared, event))
        pools[pool] = max(pools.get(pool, 0.0), energy)
    return sum(pools.values())


def _event_energy(prepared, event: int) -> float:
    declared = getattr(prepared.plan.events[event], "energy_j", None)
    energy = (float(declared) if declared is not None
              else _compiled_contact_energy(prepared.impact.contacts[event]))
    if not np.isfinite(energy) or energy < 0.0:
        raise ModalEnergyError(
            "Impact event energy must be finite and nonnegative")
    return energy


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
    values = record.work.get(owner, {})
    return _work_between(values, first, last)


def _work_between(values, first, last):
    times = sorted(values)
    if not times:
        return 0.0
    left = times[max(bisect_right(times, first) - 1, 0)]
    right = times[min(bisect_left(times, last), len(times) - 1)]
    return values[right] - values[left]


def _legacy_audits(renderer, groups, cutoffs, totals, work_by_owner):
    specs = [_legacy_group_spec(bank, segments, cutoffs)
             for _owner, bank, segments in groups]
    results = run_audits(renderer, specs)
    for (owner, _bank, _segments), (audit, work) in zip(groups, results):
        _accumulate(totals, owner, audit)
        values = work_by_owner.setdefault(owner, {})
        for point, value in zip(cutoffs, work):
            values[point] = values.get(point, 0.0) + float(value)


def _legacy_group_spec(bank, segments, cutoffs):
    start = min(item[1] for item in segments)
    drive = _segment_drive(bank, [(start, item[2]) for item in segments])
    points = np.clip(np.asarray(cutoffs) - start, 0, drive.shape[1])
    return bank, drive, None, 0, points


def _audit_group(renderer, owner, bank, segments, cutoffs, totals,
                 work_by_owner):
    group = (owner, bank, segments)
    _legacy_audits(renderer, (group,), cutoffs, totals, work_by_owner)


def _validate_events(record):
    contacts = _validated_contacts(record.prepared)
    for event in range(len(contacts)):
        _validate_record_event(record, event)


def _validated_contacts(prepared):
    _require_seating(prepared)
    events = prepared.plan.events
    contacts = prepared.impact.contacts
    if events and len(events) != len(contacts):
        raise ModalEnergyError("Impact event and contact counts differ")
    return contacts


def _validate_record_event(record, event):
    try:
        record.valid[event] = _event_energy(record.prepared, event)
        _validate_event_payload(record.prepared, event)
    except (ModalEnergyError, TypeError, ValueError, IndexError,
            OverflowError) as err:
        record.diagnostics.append((event, str(err)))


def _validate_event_payload(prepared, event):
    _validate_time(prepared.impact.contacts[event].time_s)
    pulse = np.asarray(prepared.pulses[event])
    if pulse.ndim != 1 or not np.all(np.isfinite(pulse)):
        raise ModalEnergyError("Impact event pulse must be finite and 1D")
    _validate_bank_pickups(prepared, event)
    radiation = getattr(prepared, "radiation", None)
    if radiation:
        _validate_radiation_events(radiation[1], event)


def _validate_bank_pickups(prepared, event):
    for bank in prepared.banks:
        pickup = bank.per_event_pickup_gains[event]
        if pickup.shape != (len(bank.frequency_hz),) or not np.all(
                np.isfinite(pickup)):
            raise ModalEnergyError("Impact pickup must match its modal bank")


def _validate_time(value):
    time_s = float(value)
    if not np.isfinite(time_s) or time_s < 0.0:
        raise ModalEnergyError(
            "Impact event time must be finite and nonnegative")


def _validate_radiation_events(events, index):
    for event in events:
        if event.event_index == index:
            _validate_radiation(event)


def _validate_radiation(event):
    for source in event.sources:
        if not np.all(np.isfinite(source)):
            raise ModalEnergyError("Impact radiation source must be finite")
    _validate_force(event.force)


def _validate_force(force):
    if not np.all(np.isfinite(force)):
        raise ModalEnergyError("Impact radiation force must be finite")
