"""CUDA-resident acoustic continuations and host-side RK4 scheduling."""
from dataclasses import dataclass
from math import prod

import numpy as np
import warp as wp

from . import shared_air_gpu_kernels as kernels
from .exterior import require
from .shared_air import AirState, _freeze, _indices, _result, _sample


def _faces(air, device):
    """Assign each driven node a unique slot grouped by port for summing."""
    tags = np.empty((*air.shape, 3), dtype=np.int32)
    ids = np.concatenate([t.port for t in air.traces])
    order = np.argsort(ids, kind="stable")
    slots = np.argsort(order)
    offsets = np.r_[0, np.bincount(ids).cumsum()]
    start = 0
    for trace in air.traces:
        block = np.moveaxis(tags[..., trace.axis], trace.axis, 0)
        block[trace.face] = trace.tag
        stop = start + len(trace.port)
        block[trace.face][trace.drive] = slots[start:stop]
        start = stop
    return (wp.array(tags.reshape(-1, 3), dtype=wp.vec3i, device=device),
            wp.array(ids[order], dtype=wp.int32, device=device),
            wp.array(offsets, dtype=wp.int32, device=device))


def _axis(edges, speed):
    data = np.zeros((2 * (len(edges) - 1), 4))
    data[:, 0] = np.diff(edges).repeat(2)
    data[::2, 1] = speed[:-1]
    data[1::2, 1] = -speed[1:]
    data[:, 2] = ((speed[1:] + speed[:-1]) / 2).repeat(2)
    return data


def _geometry(axes, mesh):
    return np.concatenate([_axis(a, w) for a, w in zip(axes, mesh)])


def _upload(axes, mesh, end, device):
    mid = tuple((a + b) / 2 for a, b in zip(axes, end))
    data = np.concatenate([_geometry(g, mesh) for g in (axes, mid, end)])
    return wp.array(data, dtype=wp.vec4d, device=device)


def _measure(q, shape, grid):
    book = wp.empty(len(q), wp.float64, device=q.device)
    args = [q, wp.vec3i(*shape), grid, book]
    wp.launch(kernels.energy, len(q), args, device=q.device)
    return _reduce(book, len(q), 1, None).sum()


def _reduce(book, count, rows, offsets):
    ports = 0 if offsets is None else len(offsets) - 1
    n = rows * kernels.STRIPES
    sums = wp.empty(n + 4 * ports, wp.float64, device=book.device)
    wp.launch(kernels.reduce_book, n, [book, count, sums],
              device=book.device)
    if ports:
        args = [book, count, offsets, sums]
        wp.launch(kernels.reduce_ports, 4 * ports, args, device=book.device)
    return sums.numpy()


@dataclass(frozen=True)
class DeviceField:
    _q: wp.array
    shape: tuple
    grid: wp.array
    energy_j: float

    def __post_init__(self):
        require(np.isfinite(self.energy_j), "field overflow")

    def numpy(self):
        result = self._q.numpy().reshape(self.shape)
        result.setflags(write=False)
        return result

    def __array__(self, dtype=None, copy=None):
        require(copy is not False, "CUDA readback requires a copy")
        return np.asarray(self.numpy(), dtype=dtype)

    def _ids(self, ids):
        idx = np.asarray(ids).ravel()
        require(np.all((idx >= 0) & (idx < len(self._q))), "invalid node")
        return wp.array(idx, dtype=wp.int32, device=self._q.device)

    def gather(self, ids):
        device = self._q.device
        idx = self._ids(ids)
        out = wp.empty(len(idx), wp.vec4d, device=device)
        wp.launch(kernels.gather, len(idx), [self._q, idx, out],
                  device=device)
        return out.numpy().reshape((*np.shape(ids), 4))

    def interpolate(self, corners):
        indices, weights = zip(*corners)
        ids = [np.ravel_multi_index(i, self.shape[:3]) for i in indices]
        return np.sum(self.gather(ids) * np.stack(weights), axis=0)

    def add_velocity(self, ids, delta):
        """Apply sheet impulses at unique flattened nodes in Z u units."""
        device = self._q.device
        idx = self._ids(ids)
        require(len(np.unique(ids)) == len(idx), "duplicate node")
        require(delta.shape == (len(idx), 3), "wrong velocity shape")
        velocity = wp.array(delta, dtype=wp.vec3d, device=device)
        q = wp.clone(self._q)
        wp.launch(kernels.push, len(idx), [q, idx, velocity], device=device)
        value = _measure(q, self.shape[:3], self.grid)
        return DeviceField(q, self.shape, self.grid, value)

    def error(self, other, nodes, axes, fine_axes, limits):
        device = self._q.device
        require(device == other._q.device, "different CUDA devices")
        peak = wp.zeros(1, wp.float64, device=device)
        args = [self._q, other._q, limits.pressure_pa, limits.relative,
                peak]
        kernel = kernels.node_error
        if nodes is not None:
            pairs = [_indices(a, p) + _indices(b, p)
                     for a, b, p in zip(axes, fine_axes, nodes)]
            points = np.concatenate([np.column_stack(x) for x in pairs])
            args += [wp.array(points, dtype=wp.vec4d, device=device),
                     wp.vec3i(*self.shape[:3]), wp.vec3i(*other.shape[:3])]
            kernel = kernels.spatial_error
        wp.launch(kernel, len(other._q), args, device=device)
        return peak.numpy().item()


def _stages(q, shape, tags, grid, drive, book, dt, ports):
    """Alternate stage buffers at start, midpoint twice, and end."""
    stride = sum(shape)
    current = q
    a, b = wp.empty_like(q), wp.empty_like(q)
    accum = wp.zeros_like(q)
    for index, level in enumerate((0, 1, 1, 2)):
        out = a
        a, b = b, a
        weight = (1 + int(level == 1)) / 6
        args = [q, current, out, accum, wp.vec3i(*shape), tags, grid,
                stride * level, drive, level * (len(drive) // 3),
                book, weight, dt / 2 if index < 2 else dt,
                int(index == 3), ports]
        wp.launch(kernels.stage, len(q), args, device=q.device)
        current = out
    return current


class CudaAir:
    def __init__(self, air, device):
        require(str(device).startswith("cuda"), "expected CUDA device")
        self.device = wp.get_device(device)
        require(self.device.is_cuda, "expected CUDA device")
        self.shape = air.shape
        slots = sum(len(t.port) for t in air.traces)
        entries = 6 * prod(self.shape) + 4 * slots
        require(entries < 2**31, "CUDA mesh too large")
        self.tags, self.ports, self.offsets = _faces(air, self.device)
        self.axes = air.grid.axes
        mesh = tuple(np.zeros_like(a) for a in self.axes)
        self.grid = _upload(self.axes, mesh, self.axes, self.device)

    def initial(self, axes, field, time):
        state = _freeze(axes, field, time)
        q = wp.array(field.reshape(-1, 4), dtype=wp.vec4d,
                     device=self.device)
        data = DeviceField(q, field.shape, self.grid, state.energy_j)
        return AirState(axes, data, time)

    def _grid(self, axes, end, mesh):
        if axes is self.axes and end is axes:
            return self.grid, self.grid
        grid = _upload(axes, mesh, end, self.device)
        return grid, grid[2 * sum(self.shape):]

    def advance(self, state, dt, end, mesh, speeds, traces, size):
        t = state.time_s
        require(np.isfinite(t + dt), "invalid time")
        require(isinstance(state.field, DeviceField), "need CUDA state")
        q = state.field._q
        require(q.device == self.device, "wrong CUDA device")
        grid, closing = self._grid(state.axes, end, mesh)
        times = (t, t + dt / 2, t + dt)
        v = np.concatenate([_sample(speeds, s, size) for s in times])
        drive = wp.array(v, dtype=wp.float64, device=self.device)
        count = 6 * kernels.STRIPES
        length = 6 * len(q) + 4 * len(self.ports)
        book = wp.zeros(length, wp.float64, device=self.device)
        out = _stages(q, self.shape, self.tags, grid, drive, book, dt,
                      self.ports)
        data = _reduce(book, len(q), 6, self.offsets)
        require(np.isfinite(data).all(), "invalid air work")
        ledger = data[:count].reshape(6, -1).sum(axis=1)
        ports = data[count:].reshape(size, 4).T
        field = DeviceField(out, state.field.shape, closing, ledger[5])
        after = AirState(end, field, t + dt)
        return _result(state, after, dt, ports, dt * ledger[:5])
