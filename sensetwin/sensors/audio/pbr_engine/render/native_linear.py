"""Pack connected bank components and unpack their common trajectories."""

from dataclasses import dataclass

import numpy as np

from ..core.constants import SR
from .native_batch import PbrJobKind, make_job
from .native_interval import _fill, _prepare, _unpack
from .pressure_link import track
from .shared_work import _Pending, _array, _claim, _count, _opening
from .transmission import Trace, Transmission


def _groups(banks, timeline):
    owners = {k: {k} for k in banks}
    for step in timeline:
        for link in step.values():
            _join(owners, link)
    return sorted({tuple(sorted(group)) for group in owners.values()})


def _join(owners, link):
    left, right = link.pickup
    if {left[0], right[0]} != {link.event[0]}:
        raise ValueError("cross-world transmission")
    joined = owners[left] | owners[right]
    for k in joined:
        owners[k] = joined


def _timeline(records, opening):
    previous = {key: s.link for key, s in opening.items()}
    result = []
    for record in records:
        current = track(previous, record.links)
        result.append(current)
        previous = _survivors(current, record.length)
    return result


def _survivors(step, length):
    return {k: link for k, link in step.items() if link.active == length}


def _local(step, keys):
    return {k: link for k, link in step.items() if link.pickup.keys() <= keys}


def _slots(current, previous, size):
    kept = {k: previous[k] for k in current if k in previous}
    free = iter(sorted(set(range(size)) - set(kept.values())))
    for k in current.keys():
        if k not in kept:
            kept[k] = next(free)
    return kept


def _boundaries(widths):
    boundaries = np.cumsum([0, *widths])
    return [slice(a, b) for a, b in zip(boundaries, boundaries[1:])]


def _fill_links(rows, step, prior, slots, spans):
    for key, link in step.items():
        row = rows[slots[key]]
        row[:4] = key in prior, link.active, link.stiffness, link.damping
        for k, pickup in link.pickup.items():
            dest = row[4:][spans[k]]
            dest[:] = _array(pickup, dest.shape)


def _links(timeline, opening, spans, m):
    p = _count(max(map(len, timeline)))
    rows = np.zeros((len(timeline), p, 4 + m))
    previous = {}
    inventory = []
    for i, step in enumerate(timeline):
        slots = _slots(step, previous, p)
        prior = previous if i else opening
        _fill_links(rows[i], step, prior, slots, spans)
        inventory.append(slots)
        previous = slots
    return rows, _first(opening, inventory[0], p), inventory


def _first(opening, slots, p):
    first = np.zeros(p)
    for k in opening.keys() & slots.keys():
        first[slots[k]] = opening[k].extension_m
    return first


def _channels(keys, records):
    return max(len(r.drives.get(k, {})) for k in keys for r in records)


def _forces(shape, spans, records, samples):
    forces = np.zeros(shape)
    for record, span in zip(records, samples, strict=True):
        for key, modes in spans.items():
            _fill(key, forces[:, :, modes, span], record.drives.get(key, {}))
    return forces


def _inputs(keys, banks, sizes):
    modes, radiation, initial = [], [], []
    for k, m in zip(keys, sizes, strict=True):
        modes.append(_array(banks[k].modes, (m, 4)))
        radiation.append(_array(banks[k].radiation, (m,)))
        initial.append(_array(banks[k].initial, (2, m)))
    return dict(modes=np.concatenate(modes), radiation=np.hstack(radiation),
                initial=np.hstack(initial))


@dataclass
class _Component:
    job: object
    spans: dict
    inventory: list
    prefixes: np.ndarray
    terminal: np.ndarray
    motion: np.ndarray
    traces: np.ndarray

    def sample(self, banks, step, drives, i, span, result, claims):
        report = result.transmission
        link_rows = self.prefixes[:, -len(self.traces):, span]
        for k, j in self.inventory[i].items():
            work = dict(zip(self.spans, link_rows[:, j].copy(), strict=True))
            _trace(report, k, step[k], self.traces[j, :, span], work)
        for j, key in enumerate(self.spans):
            rows = self.prefixes[j, :, span]
            events = tuple(drives.get(key, {}))
            selected = _rows(rows, events, report, key)
            result.prefixes[key] = selected
            claims[key] = self.claim(banks[key], i, span, key, events,
                                     selected, result)

    def claim(self, bank, i, span, key, events, rows, result):
        modes = self.spans[key]
        state = self.terminal[i, :, modes].copy()
        result.terminal[key] = state
        result.motion[key] = self.motion[modes, span].copy()
        before = self.terminal[i-1, :, modes] if i else bank.initial
        initial = _opening(bank.modes, before)
        return _claim(_Pending(None, events, initial, rows, state))


def _trace(report, k, link, values, work):
    e = report.opening[k].extension_m if k in report.opening else 0.
    trace = Trace(link, e, *values.copy(), work)
    trace.check()
    report.traces[k] = trace


def _rows(rows, events, report, key):
    selected = rows[:5 + 2 * len(events)].copy()
    report.external[key] = selected[5:].copy()
    for trace in report.traces.values():
        if key in trace.link.pickup:
            index = 5 + 2 * events.index(trace.link.event)
            selected[index] += trace.modal_work_j[key]
    return selected


def _component(keys, banks, records, samples, timeline, opening):
    sizes = [len(banks[k].modes) for k in keys]
    m, n = _count(sum(sizes)), _count(samples[-1].stop)
    spans = dict(zip(keys, _boundaries(sizes), strict=True))
    local = [_local(step, spans.keys()) for step in timeline]
    links, first, inventory = _links(local, opening, spans, m)
    p, channels = len(first), _channels(keys, records)
    forces = _forces((channels, 2, m, n), spans, records, samples)
    prefixes = np.empty((len(keys), 5 + 2 * channels + p, n))
    terminal = np.empty((len(records), 2, m))
    motion = np.empty((m, n), complex)
    traces = np.empty((p, 2, n))
    job = make_job(
        PbrJobKind.LINEAR_INTERVAL, sample_rate=SR,
        n_modes=m, n_samples=n, n_banks=len(keys), n_steps=len(records),
        n_links=p, n_sources=2 * channels, sizes=np.array(sizes, "i"),
        lengths=np.array([r.length for r in records], "i"),
        forces=forces, links=links, opening=first, prefixes=prefixes,
        terminal=terminal, motion=motion.view(float), traces=traces,
        **_inputs(keys, banks, sizes))
    return _Component(job, spans, inventory, prefixes, terminal,
                      motion, traces)


def _pack(banks, records, timeline, opening, samples):
    isolated, systems = {}, []
    lengths = [r.length for r in records]
    for keys in _groups(banks, timeline):
        if len(keys) > 1:
            systems.append(_component(keys, banks, records, samples,
                                      timeline, opening))
            continue
        key, = keys
        drives = [r.drives.get(key, {}) for r in records]
        isolated[key] = _prepare(key, banks[key], drives, lengths,
                                 samples[-1].stop)
    return isolated, systems


def _result(banks, packed, step, record, i, span, report):
    isolated, systems = packed
    d = record.drives
    result = _unpack(isolated, d, i, span.start, record.length)
    report.external.update({k: r[5:] for k, r in result.prefixes.items()})
    result = result._replace(transmission=report)
    claims = dict(result.banks)
    for system in systems:
        system.sample(banks, step, d, i, span, result, claims)
    return result._replace(banks=tuple((k, claims[k]) for k in banks))


def measure_linear(batch, banks, records, opening):
    """One descriptor per connected component, including isolated banks."""
    timeline = _timeline(records, opening)
    samples = _boundaries([_count(r.length) for r in records])
    packed = _pack(banks, records, timeline, opening, samples)
    isolated, systems = packed
    jobs = [s.job for s in (*isolated.values(), *systems) if s.job]
    if jobs:
        batch.run(jobs)
    return _results(banks, packed, timeline, records, samples, opening)


def _results(banks, packed, timeline, records, samples, opening):
    results = []
    for i, span in enumerate(samples):
        report = Transmission(opening)
        value = _result(banks, packed, timeline[i], records[i], i, span,
                        report)
        results.append(value)
        opening = report.closing
    return results
