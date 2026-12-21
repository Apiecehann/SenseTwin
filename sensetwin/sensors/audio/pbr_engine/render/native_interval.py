"""Pack one ordered observation per physical bank for native execution."""

from dataclasses import dataclass
from typing import NamedTuple

import numpy as np

from ..core.constants import SR
from .native_batch import PbrJobKind, make_job
from .shared_work import _Pending, _array, _claim, _count, _opening


class IntervalMeasurement(NamedTuple):
    """Step-local work prefixes and sample-opening motion from one solve."""

    banks: tuple
    terminal: dict
    motion: dict
    prefixes: dict
    transmission: object = None


@dataclass
class _History:
    job: object
    modes: np.ndarray
    opening: np.ndarray
    states: np.ndarray
    motion: np.ndarray
    rows: np.ndarray
    width: int

    def sample(self, i, start, length, events):
        m = len(self.modes)
        state = self.states[i].copy()
        before = self.states[i - 1] if i else self.opening
        energy = _opening(self.modes, before)
        motion = self.motion[start * m:(start + length) * m]
        offset = start * self.width
        stop = offset + (5 + 2 * len(events)) * length
        rows = self.rows[offset:stop].reshape(-1, length).copy()
        claim = _claim(_Pending(None, events, energy, rows, state))
        return claim, state, motion.reshape(m, length).copy(), rows


def _pack(key, steps, lengths, modes, channels, total):
    # A channel pair belongs to one local event for just this substep.
    # Pad to peak simultaneous occupancy, independent of event churn.
    forces = np.zeros(total * modes * channels)
    offset = 0
    for sources, length in zip(steps, lengths, strict=True):
        count = modes * length * channels
        block = forces[offset:offset + count]
        dest = block.reshape(channels // 2, 2, modes, length)
        _fill(key, dest, sources)
        offset += count
    return forces


def _fill(key, dest, sources):
    for i, (event, drive) in enumerate(sources.items()):
        if key[0] != event[0]:
            raise ValueError("cross-world drive")
        dest[i] = _array(drive, dest[i].shape)


def _prepare(key, bank, steps, lengths, total):
    size = len(bank.modes)
    modes = _array(bank.modes, (size, 4))
    initial = _array(bank.initial, (2, size))
    radiation = _array(bank.radiation, (size,))
    channels = 2 * max(map(len, steps))
    forces = _pack(key, steps, lengths, size, channels, total)
    states = np.empty((len(steps), 2, size))
    motion = np.empty(total * size, complex)
    rows = np.zeros(total * (5 + channels))
    job = None
    if size:
        job = make_job(
            PbrJobKind.PORT_INTERVAL, sample_rate=SR,
            modes=modes, n_modes=_count(size), n_samples=total,
            n_sources=channels, n_steps=len(steps), radiation=radiation,
            initial=initial, forces=forces, lengths=np.array(lengths, "i"),
            prefixes=rows, terminal=states, motion=motion.view(float))
    return _History(job, modes, initial, states, motion, rows, 5 + channels)


def _unpack(packed, drives, i, start, length):
    claims, terminal, motion, prefixes = [], {}, {}, {}
    for key, bank in packed.items():
        events = tuple(drives.get(key, {}))
        claim, state, values, rows = bank.sample(i, start, length, events)
        claims.append((key, claim))
        terminal[key] = state
        motion[key] = values
        prefixes[key] = rows
    return IntervalMeasurement(tuple(claims), terminal, motion, prefixes)


def measure_interval(batch, banks, drives, lengths):
    """Consume one mapping of bank to event drives per elapsed substep."""
    lengths = tuple(map(_count, lengths))
    total = _count(sum(lengths))
    if len(drives) != len(lengths):
        raise ValueError("incomplete ordered drive history")
    if any(not d.keys() <= banks.keys() for d in drives):
        raise ValueError("unknown driven bank")
    packed = {k: _prepare(k, b, [d.get(k, {}) for d in drives],
                          lengths, total) for k, b in banks.items()}
    _submit(batch, packed)
    return _measurements(packed, drives, lengths)


def _submit(batch, packed):
    jobs = [v.job for v in packed.values() if v.job is not None]
    if jobs:
        batch.run(jobs)


def _measurements(packed, drives, lengths):
    start = 0
    result = []
    for i, length in enumerate(lengths):
        result.append(_unpack(packed, drives[i], i, start, length))
        start += length
    return tuple(result)
