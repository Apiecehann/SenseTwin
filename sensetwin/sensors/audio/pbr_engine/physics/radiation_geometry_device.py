"""CUDA-only geometry-to-projection primitives without distance transfers."""
from __future__ import annotations

from dataclasses import dataclass

from . import radiation_device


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


def _cuda_tensor(torch, values, device):
    return torch.tensor(
        values, dtype=torch.float64, device=device).contiguous()


def _warp_arrays(wp, values, device):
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


def _finish(torch, distances, flags, stream, device):
    return DeviceDistance(distances, flags, device, stream)


def static_distance_device(points, receivers, times, receiver_at, sample_rate,
                           *, minimum_distance=0.0):
    """Return static-source [node, sample] distances on the current stream."""
    torch, wp = _load_runtime()
    from . import radiation_geometry_warp as geometry
    from . import radiation_geometry_warp_kernels as kernels

    points, receivers, times = geometry._inputs(
        points, receivers, times, receiver_at, sample_rate)
    receiver = geometry._sampled(receiver_at, times)
    device = torch.device("cuda", torch.cuda.current_device())
    with torch.cuda.device(device):
        values = _warp_arrays(wp, tuple(_cuda_tensor(torch, value, device)
                                        for value in (points, receiver)),
                              f"cuda:{device.index}")
        distances, flags = _allocate(torch, (len(points), len(receiver)),
                                     device)
        arrays = _warp_arrays(wp, (distances, flags), f"cuda:{device.index}")
        stream = _scoped_launch(
            wp, torch, device, kernels.static_distances,
            distances.numel(), list(values + arrays))
        distances = torch.clamp(distances, min=minimum_distance)
        return _finish(torch, distances, flags, stream, device)


def _moving_payload(points, receivers, times, receiver_at, sample_rate,
                    track_geometry, minimum):
    from . import radiation_moving_geometry_warp as geometry

    payload = geometry._attempt_inputs(
        points, receivers, times, receiver_at, sample_rate, track_geometry,
        minimum)
    if payload is None:
        raise ValueError("moving device geometry inputs are invalid")
    prepared, ratio = payload
    return prepared + (ratio,)


def moving_distance_device(points, receivers, times, receiver_at, sample_rate,
                           track_geometry, *, minimum_distance=0.0):
    """Return moving-source retarded distances on the current stream."""
    torch, wp = _load_runtime()
    from . import radiation_moving_geometry_warp_kernels as kernels

    prepared = _moving_payload(
        points, receivers, times, receiver_at, sample_rate, track_geometry,
        minimum_distance)
    points, receiver, times, current, track, ratio = prepared
    device = torch.device("cuda", torch.cuda.current_device())
    with torch.cuda.device(device):
        values = _warp_arrays(wp, tuple(
            _cuda_tensor(torch, value, device)
            for value in (track, points, receiver, times, current, ratio)),
            f"cuda:{device.index}")
        distances, flags = _allocate(torch, current.shape, device)
        arrays = _warp_arrays(wp, (distances, flags), f"cuda:{device.index}")
        stream = _scoped_launch(
            wp, torch, device, kernels.moving_distances, distances.numel(),
            list(values) + [sample_rate, minimum_distance] + list(arrays))
        return _finish(torch, distances, flags, stream, device)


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
