"""Causal, detached single monopole to fixed-position room stream."""
from collections import deque
from copy import copy, deepcopy
from dataclasses import dataclass

import numpy as np

from ..core.numeric import numeric

from ..core.constants import C_AIR, SR
from ..core.microphone import MicrophonePose
from ..core.polar import FirstOrder, Measured
from .exterior import real_array, require
from .room_batch import CpuPaths, PathSolver, RoomBatch
from .room_geometry import SegmentQuery, cpu_hits, point
from .room_paths import LATENCY, LOW

_MAX_FLIGHT = 2 * SR


@dataclass(frozen=True)
class _Packet:
    begin: int
    direction: np.ndarray
    values: np.ndarray

    @property
    def end(self):
        return self.begin + len(self.values)


def _emit(path, samples, loss):
    delay = int(np.ceil(path.length * SR / C_AIR))
    require(delay <= _MAX_FLIGHT, "flight exceeds two seconds")
    blend = (1 - 10 ** (-loss * path.length / 20)) / 2
    taps = np.convolve(path.taps, [1 - blend, blend])
    values = np.convolve(samples, taps)
    require(np.isfinite(values).all(), "wave overflow")
    return _Packet(delay, path.direction, values)


def _group(packets, count):
    active = [p for p in packets if p.begin < count]
    future = []
    for packet in packets:
        if packet.end > count:
            start = max(packet.begin, count)
            tail = packet.values[start - packet.begin:]
            remaining = _Packet(start - count, packet.direction, tail.copy())
            future.append(remaining)
    return active, future


def _receive(active, pose, polar, count, residual):
    if not active:
        return np.pad(residual, (0, count))
    world = np.stack([p.direction for p in active])
    local = numeric(750, pose.quaternion_xyzw, world, world.size)
    taps = polar.taps(local.reshape(world.shape))
    size = max(count + taps.shape[1] - 1, len(residual))
    output = np.pad(residual, (0, size - len(residual)))
    for packet, response in zip(active, taps):
        begin = packet.begin
        part = np.convolve(packet.values[:count - begin], response)
        output[begin:begin + len(part)] += part
    return output


class RoomStream:
    """Render consecutive blocks with scene state held over each block."""

    latency_samples = LATENCY

    def __init__(self, position, *,
                 polar: FirstOrder | Measured = FirstOrder(),
                 pitch_m=.06, order=2, nearby=(),
                 air_db_m=0., query: SegmentQuery = cpu_hits,
                 solver: PathSolver | None = None):
        self._mic = point(position)
        self._nearby = frozenset(nearby)
        self._polar = polar
        require(solver is None or query is cpu_hits, "ambiguous solver")
        self._solver = CpuPaths(query) if solver is None else solver
        self._pitch = pitch_m
        self._order = order
        self._loss = air_db_m
        require(0 <= air_db_m < np.inf, "invalid air loss")
        require(0 < pitch_m <= .08, "unsupported quadrature pitch")
        self._pending = []
        self._residual = np.empty(0)
        self._kernel_limit = np.inf

    def observe(self, window_samples, *, max_kernel_samples=len(LOW) + 1):
        """Start an independent timeline at rest with these settings."""
        stream = copy(self)
        stream._pending = []
        stream._residual = np.empty(0)
        stream._kernel_limit = max_kernel_samples
        width = self._polar.taps(np.array([[1., 0., 0.]])).shape[1]
        return RoomObservation(stream, window_samples, width)

    def _new(self, samples, batch):
        if not samples.any():
            return []
        paths = batch.solve(self._solver)[0, 0]
        packets = []
        used = sum(p.values.nbytes for p in self._pending)
        for path in paths:
            require(len(path.taps) <= self._kernel_limit, "path kernel limit")
            packet = _emit(path, samples, self._loss)
            used += packet.values.nbytes
            require(used <= 256 * 1024**2, "wave storage limit")
            packets.append(packet)
        return packets

    def _prepare(self, strength_pa_m, source, pose, panels):
        samples = real_array(strength_pa_m)
        require(samples.ndim == 1, "expected mono emission")
        count = len(samples)
        require(0 < count <= 4096, "unsupported block size")
        require(np.array_equal(self._mic, pose.position), "moving mic")
        batch = RoomBatch(
            [point(source)], [self._mic], panels, nearby=self._nearby,
            pitch_m=self._pitch, order=self._order,
        )
        return samples, batch, pose

    def process(self, strength_pa_m, source, pose: MicrophonePose,
                panels=()):
        """Return the next pressure block. Feed zeros to drain flight."""
        block = self._prepare(strength_pa_m, source, pose, panels)
        return self._render(*block)

    def _render(self, samples, batch, pose):
        count = len(samples)
        fresh = self._new(samples, batch)
        active, pending = _group(self._pending + fresh, count)
        output = _receive(active, pose, self._polar, count, self._residual)
        require(np.isfinite(output).all(), "pressure overflow")
        self._pending = pending
        self._residual = output[count:].copy()
        return output[:count].copy()


def _positive(value):
    require(type(value) is int and value > 0, "positive sample count")
    return value


class RoomObservation:
    """Record every block and solve lazily through requested windows."""

    def __init__(self, stream, window, width):
        self._stream = stream
        self._window = _positive(window)
        # A K-tap path and two-tap air loss add K trailing samples.
        self._tail = _MAX_FLIGHT + _positive(stream._kernel_limit) + width - 1
        self._blocks = deque()
        self._pressure = deque()
        self._end = 0

    def advance(self, strength_pa_m, source, pose: MicrophonePose,
                panels=()):
        """Record without solving. Return the exclusive end sample."""
        block = self._stream._prepare(
            strength_pa_m, source, deepcopy(pose), deepcopy(tuple(panels)),
        )
        end = self._end + len(block[0])
        self._blocks.append((end, block))
        self._end = end
        self._expire(end - self._window)
        return end

    def _expire(self, earliest):
        while self._pressure and self._pressure[0][0] <= earliest:
            self._pressure.popleft()
        while self._blocks and self._blocks[0][0] + self._tail <= earliest:
            self._blocks.popleft()
            self._stream._pending = []
            self._stream._residual = np.empty(0)

    def _replay(self, stop):
        # Rendering replaces both state buffers without modifying either.
        trial = copy(self._stream)
        fresh = []
        for end, block in self._blocks:
            fresh.append((end, trial._render(*block)))
            if end >= stop:
                break
        return trial, fresh

    def _solve(self, stop):
        if self._pressure and self._pressure[-1][0] >= stop:
            return
        trial, fresh = self._replay(stop)
        self._stream = trial
        self._pressure.extend(fresh)
        for _ in fresh:
            self._blocks.popleft()
        self._expire(self._end - self._window)

    def read(self, start, stop):
        """Copy pressure in absolute samples [start, stop) from origin 0."""
        require(type(start) is int and type(stop) is int, "sample indices")
        earliest = max(0, self._end - self._window)
        require(earliest <= start < stop <= self._end, "outside history")
        self._solve(stop)
        parts = []
        for end, values in self._pressure:
            begin = end - len(values)
            if start < end and begin < stop:
                parts.append(values[max(0, start - begin):stop - begin])
        return np.concatenate(parts)
