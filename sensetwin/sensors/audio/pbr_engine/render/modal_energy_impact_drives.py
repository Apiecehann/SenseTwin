"""Sparse impact forcing spans and chronological checkpoint boundaries."""
from __future__ import annotations

import numpy as np

from ..core.constants import SR
from .modal_energy import ModalEnergyError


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


def _prepared_extents(prepared):
    return tuple(_pulse_extent(prepared.pulses[event],
                               _event_onset(prepared, event), prepared.n)
                 for event in range(len(prepared.impact.contacts)))


def _pulse_span(bank, extents, prepared):
    first = min((item[0] for item in extents), default=0)
    last = max((item[1] for item in extents), default=0)
    drive = np.zeros((len(bank.frequency_hz), max(0, last - first)))
    for event, (start, stop) in enumerate(extents):
        if stop > start:
            onset = _event_onset(prepared, event)
            local = prepared.pulses[event, start - onset:stop - onset]
            _add_pulse(drive, 0, bank, bank.per_event_pickup_gains[event],
                       local, 0, stop - start)
    return first, drive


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


def _global_impact_groups(prepared_items, owners):
    groups = {}
    for prepared_index, prepared in enumerate(prepared_items):
        _require_seating(prepared)
        extents = _prepared_extents(prepared)
        for compiled_group, bank in zip(prepared.plan.groups, prepared.banks):
            members = tuple(member.id
                            for member in compiled_group.group.members)
            owners.register(members)
            key = (owners.label(members), _bank_identity(bank),
                   _bank_signature(bank))
            start, drive = _pulse_span(bank, extents, prepared)
            _add_impact_group(groups, key, bank, (prepared_index, start, drive))
    return tuple(groups.values())


def _add_impact_group(groups, key, bank, segment):
    if key not in groups:
        groups[key] = (key[0], bank, [])
    groups[key][2].append(segment)


def _require_seating(prepared):
    if prepared.seating is not None and not np.allclose(
            prepared.seating, 1.0, rtol=0.0, atol=1.0e-12):
        raise ModalEnergyError(
            "Impact energy audit requires unit seating decay")


def _bank_identity(bank):
    base = getattr(bank, "radiation_source", None)
    return id(base if base is not None else bank)


def _bank_signature(bank):
    resistance = getattr(bank, "radiation_resistance", np.zeros(0))
    arrays = (bank.frequency_hz, bank.mass_kg, bank.rt60_s,
              bank.radiation_gain.real, bank.radiation_gain.imag, resistance)
    return tuple(float(value) for array in arrays for value in array)


def _checkpoint_samples(prepared_items, n_samples):
    samples = {0}
    indexed = tuple(enumerate(prepared_items))
    for _onset, entry in _all_forcing_entries(indexed, n_samples):
        samples.update(entry[2:])
    return tuple(sorted(samples))


def _all_forcing_entries(indexed, n_samples):
    for prepared_index, prepared in indexed:
        yield from _prepared_forcing_entries(prepared_index, prepared,
                                             n_samples)


def _forcing_clusters(prepared_items, n_samples: int):
    rows = _global_forcing_rows(tuple(enumerate(prepared_items)), n_samples)
    clusters = []
    for entries, start, stop in rows:
        if clusters and _overlaps_cluster(clusters[-1], start):
            old_entries, old_start, old_stop = clusters[-1]
            clusters[-1] = (old_entries + entries, old_start,
                            max(old_stop, stop))
        else:
            clusters.append((entries, start, stop))
    return clusters


def _overlaps_cluster(cluster, start):
    return start == cluster[1] or start < cluster[2]


def _global_forcing_rows(indexed_items, n_samples: int) -> list:
    groups = {}
    for prepared_index, prepared in indexed_items:
        for onset, entry in _prepared_forcing_entries(
                prepared_index, prepared, n_samples):
            groups.setdefault(onset, []).append(entry)
    rows = [_forcing_row(entries) for entries in groups.values()]
    rows.sort(key=lambda row: row[1])
    return rows


def _prepared_forcing_entries(prepared_index, prepared, n_samples: int):
    for event_index, contact in enumerate(prepared.impact.contacts):
        onset = int(np.floor(float(contact.time_s) * SR))
        first, stop = _pulse_extent(prepared.pulses[event_index],
                                    onset, n_samples)
        yield onset, (prepared_index, event_index, first, stop)


def _forcing_row(entries):
    start = min(item[2] for item in entries)
    stop = max(item[3] for item in entries)
    identities = tuple((item[0], item[1]) for item in entries)
    return identities, start, stop
