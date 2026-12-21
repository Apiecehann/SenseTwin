"""Project measured emissions into bounded, additive receiver intervals."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..core.constants import C_AIR
from .statistical_friction_texture import MAX_TAPS, RETARDED_CONTEXT

_MAX_DELAY = RETARDED_CONTEXT - MAX_TAPS


@dataclass(frozen=True)
class Emission:
    start: int
    position: np.ndarray
    pressure: np.ndarray

    def remaining(self, first):
        if first >= len(self.pressure):
            return None
        return Emission(self.start + first, self.position.copy(),
                        self.pressure[first:].copy())

    @property
    def stop(self):
        return self.start + len(self.pressure)


def emissions(start, pressure, positions, active):
    """Each measured position owns its active half-open source samples."""
    moved = np.any(positions[1:] != positions[:-1], axis=1)
    changed = moved | (active[1:] != active[:-1])
    edges = np.r_[0, np.flatnonzero(changed) + 1, len(active)]
    for first, stop in zip(edges, edges[1:]):
        if active[first]:
            yield Emission(start + first, positions[first],
                           pressure[first:stop])


def commit_pressure(pcm, start, packets, listeners, sample_rate):
    """Add signed arrivals and retain only samples still in flight."""
    count = min(len(pcm), packets[-1].stop + _MAX_DELAY - start)
    output = np.zeros(pcm[:max(0, count)].shape)
    future = []
    times = (start + np.arange(len(output))) / sample_rate
    receivers = tuple(np.broadcast_to(item.receiver_at(times), (len(times), 3))
                      for item in listeners)
    for packet in packets:
        remainder = _project(packet, output, start, receivers, sample_rate)
        if remainder is not None:
            future.append(remainder)
    pcm[:len(output)] += output
    return output, future


def _project(packet, output, start, receivers, sr):
    first = max(start, packet.start)
    stop = min(start + len(output), packet.stop + _MAX_DELAY)
    if first >= stop:
        return None
    section = slice(first - start, stop - start)
    indices = np.arange(first - packet.start, stop - packet.start)
    earliest = len(packet.pressure)
    for channel, positions in enumerate(receivers):
        passed = _receive(packet, indices, positions[section], sr,
                          output[section, channel])
        earliest = min(earliest, passed)
    return packet.remaining(earliest)


def _receive(packet, indices, receiver, sr, output):
    distance = np.linalg.norm(receiver - packet.position, axis=1)
    delay = distance * (sr / C_AIR)
    sample = indices - delay
    _check_delay(delay, sample, len(packet.pressure))
    # Zero guards partition the same linear interpolant across chunks.
    axis = np.arange(-1, len(packet.pressure) + 1)
    values = np.pad(packet.pressure, 1)
    output += np.interp(sample, axis, values) / np.maximum(distance, 1.e-6)
    # For subsonic receivers retarded time cannot decrease.
    return max(0, int(np.floor(sample[-1])))


def _check_delay(delay, sample, count):
    if not np.all(np.isfinite(delay)):
        raise ValueError("Nonfinite microphone distance")
    if np.any((sample < count) & (delay > _MAX_DELAY)):
        raise ValueError("Propagation delay exceeds bounded context")


class PendingArrivals:
    """Only the next uncommitted receiver interval may drain each tail."""

    def __init__(self):
        self._pending = {}

    def retain(self, key, cursor, packets):
        if packets:
            self._pending.setdefault(key, (cursor, []))[1].extend(packets)

    def drain(self, pcm, first, origin, listeners, sr, energy):
        for key, (cursor, packets) in tuple(self._pending.items()):
            start = max(cursor, origin + first)
            if start >= origin + len(pcm):
                continue
            values, future = commit_pressure(
                pcm[start - origin:], start, packets, listeners, sr)
            del self._pending[key]
            self.retain(key, start + len(values), future)
            measured = energy.listener_energy(key, values, sr, start, start)
            energy.pairs[key].add_arrivals(measured)
