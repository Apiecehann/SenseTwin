"""CUDA-only geometry-to-projection primitives without distance transfers."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import radiation_device
from .radiation_budget import Budget, fp64_bytes


@dataclass(frozen=True)
class DeviceDistance:
    """CUDA FP64 [node, sample] distances and geometry validity flags."""

    distances: object
    flags: object
    device: object
    stream: object

    def to_host(self):
        """Synchronize this stream and copy distances to NumPy explicitly."""
        import torch

        with torch.cuda.device(self.device):
            with torch.cuda.stream(self.stream):
                self.stream.synchronize()
                return self.distances.detach().cpu().numpy()

    def validate(self):
        """Synchronize explicitly and reject flagged geometry."""
        import torch

        with torch.cuda.device(self.device):
            with torch.cuda.stream(self.stream):
                self.stream.synchronize()
                invalid = bool(self.flags.detach().cpu().any().item())
        if invalid:
            raise ValueError("device geometry contains invalid distances")
        return self


def _load_runtime():
    import torch
    import warp as wp

    if not torch.cuda.is_available() or wp.get_cuda_device_count() < 1:
        raise RuntimeError("device radiation geometry requires CUDA")
    return torch, wp


def _packed_arrays(torch, wp, values, shapes, device):
    """Upload one contiguous FP64 payload and expose contiguous Warp views."""
    flattened = [np.ascontiguousarray(value, dtype=np.float64).reshape(-1)
                 for value in values]
    packed = torch.as_tensor(
        np.concatenate(flattened), dtype=torch.float64, device=device)
    arrays = []
    first = 0
    for host, shape in zip(flattened, shapes):
        last = first + host.size
        arrays.append(wp.from_torch(
            packed[first:last].view(shape), dtype=wp.float64))
        first = last
    return arrays


def _warp_outputs(wp, values, device):
    return tuple(wp.from_torch(value) for value in values)


def _allocate(torch, shape, device):
    return (torch.empty(shape, dtype=torch.float64, device=device),
            torch.zeros(shape, dtype=torch.int32, device=device))


def _scoped_launch(wp, torch, device, kernel, dim, inputs):
    stream = torch.cuda.current_stream(device)
    with wp.ScopedStream(wp.stream_from_torch(stream),
                         sync_enter=False, sync_exit=False):
        wp.launch(kernel, dim=dim, inputs=inputs,
                  device=f"cuda:{device.index}")
    return stream


def static_distance_device(points, receivers, times, receiver_at, sample_rate,
                           *, minimum_distance=0.0):
    """Return static-source [node, sample] distances on the current stream."""
    torch, wp = _load_runtime()
    from . import radiation_geometry_warp as geometry
    from . import radiation_geometry_warp_kernels as kernels

    points, receivers, times = geometry._inputs(
        points, receivers, times, receiver_at, sample_rate)
    receiver = geometry._sampled(receiver_at, times)
    Budget(device=fp64_bytes((len(points), len(receiver))) * 2).checked()
    device = torch.device("cuda", torch.cuda.current_device())
    with torch.cuda.device(device):
        values = _packed_arrays(
            torch, wp, (points, receiver),
            (points.shape, receiver.shape), device)
        distances, flags = _allocate(torch, (len(points), len(receiver)),
                                     device)
        arrays = _warp_outputs(wp, (distances, flags), f"cuda:{device.index}")
        stream = _scoped_launch(
            wp, torch, device, kernels.static_distances,
            distances.numel(), list(values) + list(arrays))
        distances = torch.clamp(distances, min=minimum_distance)
        return DeviceDistance(distances, flags, device, stream)


def _moving_payload(points, receivers, times, receiver_at, sample_rate,
                    track_geometry):
    from . import radiation_moving_geometry_warp as geometry

    payload = geometry._local_inputs(
        points, receivers, times, receiver_at, sample_rate, track_geometry)
    if payload is None:
        raise ValueError("moving device geometry inputs are invalid")
    return payload


def _moving_estimate(points, receiver, track):
    shape = (len(points), len(receiver))
    host = fp64_bytes((len(track), 7), (len(points), 3),
                      receiver.shape, (len(receiver),))
    device = host + fp64_bytes(shape) * 2 + 4 * shape[0] * shape[1]
    return Budget(host=host, device=device)


def moving_distance_device(points, receivers, times, receiver_at, sample_rate,
                           track_geometry, *, minimum_distance=0.0):
    """Return moving-source retarded distances on the current stream."""
    torch, wp = _load_runtime()
    from . import radiation_moving_geometry_device_kernels as kernels

    points, receiver, times, track, _base = _moving_payload(
        points, receivers, times, receiver_at, sample_rate, track_geometry)
    _moving_estimate(points, receiver, track).checked()
    device = torch.device("cuda", torch.cuda.current_device())
    with torch.cuda.device(device):
        values = _packed_arrays(
            torch, wp, (track, points, receiver, times),
            (track.shape, points.shape, receiver.shape, times.shape), device)
        shape = (len(points), len(receiver))
        distances, flags = _allocate(torch, shape, device)
        current = torch.empty(shape, dtype=torch.float64, device=device)
        local = torch.empty(len(times), dtype=torch.float64, device=device)
        ratios = torch.empty(len(times), dtype=torch.float64, device=device)
        arrays = _warp_outputs(
            wp, (current, local, ratios, distances, flags),
            f"cuda:{device.index}")
        _scoped_launch(
            wp, torch, device, kernels.prepare_current, distances.numel(),
            list(values) + [sample_rate, minimum_distance, arrays[0]])
        _scoped_launch(
            wp, torch, device, kernels.prepare_ratios, len(times),
            list(values[:2]) + values[3:] + [sample_rate, arrays[1]])
        _scoped_launch(
            wp, torch, device, kernels.broadcast_ratio, 1,
            [arrays[1], arrays[2]])
        stream = _scoped_launch(
            wp, torch, device, kernels.moving_distances, distances.numel(),
            list(values) + [arrays[0], arrays[2], sample_rate, minimum_distance]
            + list(arrays[3:]))
        return DeviceDistance(distances, flags, device, stream)


def _project(handle, frequencies, weights, modes, full_modes):
    track = radiation_device.project_nodes_device(
        handle.distances.T, frequencies, weights, modes,
        full_modes=full_modes)
    return track, handle


def project_static_device(points, receivers, times, receiver_at, sample_rate,
                          frequencies, weights, modes, *,
                          minimum_distance=0.0, full_modes=None):
    """Chain static device geometry directly into device projection."""
    handle = static_distance_device(
        points, receivers, times, receiver_at, sample_rate,
        minimum_distance=minimum_distance)
    return _project(handle, frequencies, weights, modes, full_modes)


def project_moving_device(points, receivers, times, receiver_at, sample_rate,
                          track_geometry, frequencies, weights, modes, *,
                          minimum_distance=0.0, full_modes=None):
    """Chain moving device geometry directly into device projection."""
    handle = moving_distance_device(
        points, receivers, times, receiver_at, sample_rate, track_geometry,
        minimum_distance=minimum_distance)
    return _project(handle, frequencies, weights, modes, full_modes)
