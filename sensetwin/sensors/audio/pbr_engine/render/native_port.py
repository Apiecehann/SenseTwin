"""Pack fixed projected loads for a single coupled native interval."""

from collections import defaultdict
from math import fsum
from sys import float_info

import numpy as np

from ..core.constants import SR
from ..physics.geometry_tolerance import tolerances
from ..physics.pair_prefix import _loaded
from ..physics.prefix_balance import _point_work
from .native_batch import NativeBatch, PbrJobKind, make_job
from .shared_work import (
    Measurement, _Pending, _array, _claim, _count, _opening, measure_shared,
)


def _eligible(data, solve, stored):
    if solve.interaction in stored or "solve_checksum" not in data:
        return False
    suffix = ":" + data["solve_checksum"].tobytes().hex()
    return solve.solve_id.endswith(suffix) and _loaded(data, solve)


def limits_for(state, binding, step, changes):
    data = binding.contact_points()
    stored = dict(state.compression)
    prior = dict(state.unallocated)
    solves = {s.interaction: s for s in step.coupled_solves}
    local = tolerances(binding, solves, step.faces)
    shifts = {f.solve.interaction: change
              for f, change in zip(step.faces, changes, strict=True)}
    return {key: _limits(s, prior.get(key, 0.), local.get(key, 0.),
                         shifts.get(key, 0.))
            for key, s in solves.items() if _eligible(data, s, stored)}


def _limits(solve, prior, local, shift):
    rows = tuple(map(_point_work, solve.points))
    normal, friction = map(fsum, zip(*rows))
    current = -fsum(v for row in rows for v in row)
    n, f = max(0., -normal), max(0., -friction) + local
    full = max(0., -friction) + max(local, shift)
    joint = current
    if prior and normal > 0.:
        return float_info.max, full, current + prior, n, f, joint
    return n, full, joint, n, f, joint


def _forces(keys, drives, sizes, events, samples):
    result = np.zeros((len(events), 2, sum(sizes)))
    start = 0
    for key, size in zip(keys, sizes, strict=True):
        for event, drive in drives.get(key, {}).items():
            row = result[events.index(event), :, start:start + size]
            _held(row, drive, samples, key, event)
        start += size
    return result


def _held(row, drive, samples, key, event):
    if key[0] != event[0]:
        raise ValueError("cross-world drive")
    _constant(row, drive, samples)


def _constant(row, drive, samples):
    for dest, src in zip(row, drive, strict=True):
        src = _array(src, (len(dest), samples))
        dest[:] = src[:, 0]
        if not np.all(src == dest[:, None]):
            raise ValueError("expected fixed projected load")


def _inputs(banks, keys, sizes):
    modes, radiation, initial = [], [], []
    for key, n in zip(keys, sizes, strict=True):
        bank = banks[key]
        modes.append(_array(bank.modes, (n, 4)))
        radiation.append(_array(bank.radiation, (n,)))
        initial.append(_array(bank.initial, (2, n)).ravel())
    return dict(modes=np.concatenate(modes),
                radiation=np.concatenate(radiation),
                initial=np.concatenate(initial))


def _submit(batch, banks, keys, drives, events, samples, limits):
    sizes = [len(banks[k].modes) for k in keys]
    total = _count(sum(sizes))
    channels = 2 * len(events)
    gain = np.ones((len(events), 2))
    rows = np.empty((len(keys), 5 + channels, samples))
    terminal = np.empty(2 * total)
    motion = np.empty((total, samples), complex)
    caps = np.empty((len(events), 6))
    for i, key in enumerate(events):
        caps[i] = _array(limits.get(key, (float_info.max,) * 6), (6,))
    job = make_job(
        PbrJobKind.PORT_WORK, sample_rate=SR, n_modes=total,
        n_sources=channels, n_banks=len(keys), n_samples=samples,
        sizes=np.array(sizes, np.int32), limits=caps,
        forces=_forces(keys, drives, sizes, events, samples),
        prefixes=rows, terminal=terminal, motion=motion.view(float),
        transmission=gain, **_inputs(banks, keys, sizes))
    batch.run([job])
    return dict(zip(events, map(tuple, gain))), rows, terminal, motion


def _pending(bank, events, rows, terminal):
    opening = _opening(bank.modes, bank.initial)
    return _Pending(None, events, opening, rows, terminal)


def _unpack(banks, drives, events, samples, packed):
    gain, rows, states, values = packed
    start = index = 0
    claims, terminal, motion = [], {}, {}
    for key, bank in banks.items():
        n = len(bank.modes)
        stop = start + n
        terminal[key] = states[2 * start:2 * stop].reshape(2, n)
        motion[key] = values[start:stop]
        active = tuple(drives.get(key, {}))
        selected = _rows(rows, n, index, samples, events, active)
        pending = _pending(bank, active, selected, terminal[key])
        claims.append((key, _claim(pending)))
        start = stop
        index += bool(n)
    return Measurement(tuple(claims), terminal, motion, gain)


def _rows(rows, count, index, samples, events, active):
    if not count:
        return np.zeros((5 + 2 * len(active), samples))
    if events == active:
        return rows[index]
    return rows[index, _keep(events, active)]


def _keep(events, active):
    keep = list(range(5))
    for key in active:
        i = 5 + events.index(key) * 2
        keep.extend((i, i + 1))
    return keep


def measure_port(batch, banks, drives, samples, limits, *, order=None):
    if not drives.keys() <= banks.keys():
        raise ValueError("unknown driven bank")
    keys = [k for k, b in banks.items() if len(b.modes)]
    if order is None:
        order = (e for d in drives.values() for e in d)
    events = tuple(dict.fromkeys(order))
    packed = _submit(batch, banks, keys, drives, events, _count(samples),
                     limits)
    return _unpack(banks, drives, events, samples, packed)


def transmit(drives, gain):
    for items in drives.values():
        for key, drive in items.items():
            _scale(drive, gain[key])


def _scale(drive, pair):
    for row, value in zip(drive, pair, strict=True):
        if value != 1.:
            row *= value


def unrestricted(batch, banks, family):
    if family is not None or not isinstance(batch, NativeBatch):
        return None
    return {} if any(len(b.modes) for b in banks.values()) else None


def _add(drives, event, load):
    if event not in drives:
        drives[event] = load
        return
    drives[event].normal[:] += load.normal
    drives[event].friction[:] += load.friction


def _project(projections, loads):
    drives = defaultdict(dict)
    for ordinal, wrench in loads.items():
        point = projections[ordinal]
        for key, load in point.drives(wrench):
            _add(drives[key], point.event, load)
    return dict(drives)


def evaluate(batch, banks, samples, projections, loads, limits, cached):
    drives = cached or _project(projections, loads)
    if limits is None:
        result = measure_shared(batch, banks, drives, samples=samples,
                                sample_rate=SR)
    else:
        cached.update(drives)
        # Each bank sees a subsequence of the original point order.
        order = (p.event for p in projections.values())
        result = measure_port(batch, banks, drives, samples, limits,
                              order=order)
        transmit(drives, result.transmission)
    return result, drives
