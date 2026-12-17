"""Content-keyed device retention for immutable radiation batch payloads."""
from __future__ import annotations

from collections import OrderedDict
from hashlib import sha256
from threading import RLock

import numpy as np

from . import radiation_budget

_CACHE_VERSION = 1
_MAX_ENTRIES = 16


def _array_digest(values):
    array = np.ascontiguousarray(values)
    digest = sha256(_CACHE_VERSION.to_bytes(4, "little"))
    digest.update(str(array.dtype).encode("ascii"))
    digest.update(str(array.shape).encode("ascii"))
    digest.update(array.tobytes())
    return digest.digest()


def window_key(tasks, layout, device_index):
    """Identify static contents and the complete packed layout, not poses."""
    static = []
    for task in tasks:
        arrays = [task.frequencies, task.weights, task.modes.real,
                  task.modes.imag]
        if task.points is not None:
            arrays.append(task.points)
        static.append((task.mode_kind, task.geometry_kind,
                       tuple(_array_digest(array) for array in arrays)))
    packed = (layout.task_meta.tobytes(), layout.block_offsets.tobytes(),
              layout.geometry_offsets.tobytes(),
              layout.partial_offsets.tobytes(),
              layout.output_offsets.tobytes())
    return _CACHE_VERSION, device_index, tuple(static), packed


def _dynamic_parts(task, cursor):
    """Return packed values with their immutable/dynamic classification."""
    if task.distances is not None:
        parts = [(task.distances, True), (task.frequencies, False),
                 (task.weights, False), (task.modes.real, False),
                 (task.modes.imag, False)]
    else:
        offsets = _offsets(task, cursor)
        padding = offsets[3] - (
            cursor + task.nodes * 3 + task.samples * 3 + task.samples)
        track = np.zeros((1, 7)) if task.track is None else task.track
        parts = [(task.points, False), (task.receivers, True),
                 (task.times, True), (np.zeros(padding), False),
                 (track, True), (task.frequencies, False),
                 (task.weights, False), (task.modes.real, False),
                 (task.modes.imag, False)]
    return [(np.ascontiguousarray(
        value, dtype=np.float64).reshape(-1), dynamic)
        for value, dynamic in parts]


def _offsets(task, cursor):
    """Mirror the packed task offsets without importing the CUDA executor."""
    offsets = [cursor]
    if task.distances is not None:
        sizes = [task.nodes * task.samples, len(task.frequencies),
                 task.nodes, task.modes.size, task.modes.size]
        offsets.extend(offsets[-1] + size for size in sizes)
        return offsets
    sizes = [task.nodes * 3, task.samples * 3, task.samples]
    offsets.extend(offsets[-1] + size for size in sizes)
    offsets[-1] += (-offsets[-1]) % 7
    track = 7 if task.track is None else task.track.size
    sizes = [track, len(task.frequencies), task.nodes,
             task.modes.size, task.modes.size]
    offsets.extend(offsets[-1] + size for size in sizes)
    return offsets


def dynamic_payload(tasks, layout):
    """Pack only per-window values and their destinations in cached storage."""
    parts, destinations = [], []
    cursor = count = 0
    for task in tasks:
        start = cursor
        for values, dynamic in _dynamic_parts(task, cursor):
            if dynamic:
                parts.append(values)
                destinations.append((cursor, values.size))
            cursor += values.size
        cursor = _offsets(task, start)[-1]
        count = cursor
    scalars = np.asarray([
        value for task in tasks
        for value in (task.sample_rate, task.minimum_distance, task.ratio)],
        dtype=np.float64)
    total = count + 3 * len(tasks)
    scalar_start = count + (-total) % 7
    destinations.append((scalar_start, scalars.size))
    parts.append(scalars)
    return np.concatenate(parts), destinations


class DeviceInputCache:
    """Bounded LRU of immutable full packed payloads."""

    def __init__(self):
        self._entries = OrderedDict()
        self._bytes = 0
        self._evictions = 0
        self._lock = RLock()

    @property
    def byte_limit(self):
        return max(1, radiation_budget._DEVICE_BYTES // 2)

    def get(self, key):
        with self._lock:
            entry = self._entries.get(key)
            if entry is not None:
                self._entries.move_to_end(key)
            return entry

    def reserve(self, working_bytes, protected=None):
        """Evict deterministically until cache plus live work fits budget."""
        with self._lock:
            if working_bytes > radiation_budget._DEVICE_BYTES:
                raise RuntimeError(
                    f"device batch budget exceeded: {working_bytes} bytes")
            while self._entries and (
                    self._bytes + working_bytes
                    > radiation_budget._DEVICE_BYTES):
                key = next(iter(self._entries))
                if key == protected and len(self._entries) > 1:
                    self._entries.move_to_end(key)
                    key = next(iter(self._entries))
                self._remove(key)
                self._evictions += 1

    def put(self, key, tensor):
        with self._lock:
            nbytes = int(tensor.numel()) * tensor.element_size()
            if key in self._entries:
                self._remove(key)
            if nbytes > self.byte_limit:
                return False
            full = len(self._entries) >= _MAX_ENTRIES
            while self._entries and (full or
                                     self._bytes + nbytes > self.byte_limit):
                self._evict()
            self._entries[key] = tensor
            self._bytes += nbytes
            return True

    def _remove(self, key):
        tensor = self._entries.pop(key)
        self._bytes -= int(tensor.numel()) * tensor.element_size()

    def _evict(self):
        self._remove(next(iter(self._entries)))
        self._evictions += 1

    @property
    def stats(self):
        with self._lock:
            return dict(entries=len(self._entries), bytes=self._bytes,
                        byte_limit=self.byte_limit,
                        evictions=self._evictions)

    def clear(self):
        with self._lock:
            self._entries.clear()
            self._bytes = 0
            self._evictions = 0


_CACHE = DeviceInputCache()


def clear_cache():
    """Release retained inputs and reset render-session diagnostics."""
    _CACHE.clear()
