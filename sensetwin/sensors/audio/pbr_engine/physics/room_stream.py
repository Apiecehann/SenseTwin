"""Causal, detached single monopole to fixed-position room stream."""
from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation

from ..core.constants import C_AIR, SR
from ..core.microphone import MicrophonePose
from ..core.polar import FirstOrder, Measured
from .exterior import real_array, require
from .room_batch import CpuPaths, PathSolver, RoomBatch
from .room_geometry import SegmentQuery, cpu_hits, point
from .room_paths import LATENCY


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
    require(delay <= 2 * SR, "flight exceeds two seconds")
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
    rotation = Rotation.from_quat(pose.quaternion_xyzw)
    world = np.stack([p.direction for p in active])
    taps = polar.taps(rotation.inv().apply(world))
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

    def _new(self, samples, batch):
        if not samples.any():
            return []
        paths = batch.solve(self._solver)[0, 0]
        packets = []
        used = sum(p.values.nbytes for p in self._pending)
        for path in paths:
            packet = _emit(path, samples, self._loss)
            used += packet.values.nbytes
            require(used <= 256 * 1024**2, "wave storage limit")
            packets.append(packet)
        return packets

    def process(self, strength_pa_m, source, pose: MicrophonePose,
                panels=()):
        """Return the next pressure block. Feed zeros to drain flight."""
        samples = real_array(strength_pa_m)
        require(samples.ndim == 1, "expected mono emission")
        count = len(samples)
        require(0 < count <= 4096, "unsupported block size")
        require(np.array_equal(self._mic, pose.position), "moving mic")
        batch = RoomBatch(
            [point(source)], [self._mic], panels, nearby=self._nearby,
            pitch_m=self._pitch, order=self._order,
        )
        fresh = self._new(samples, batch)
        active, pending = _group(self._pending + fresh, count)
        output = _receive(active, pose, self._polar, count, self._residual)
        require(np.isfinite(output).all(), "pressure overflow")
        self._pending = pending
        self._residual = output[count:].copy()
        return output[:count].copy()
