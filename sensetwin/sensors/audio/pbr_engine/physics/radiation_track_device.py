"""Budget-bounded CUDA moving-surface gain projection for effective modes."""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar

import numpy as np

from . import radiation_device, radiation_geometry_device
from .radiation_budget import Budget, fp64_bytes
from .posed_radiation_geometry import supported_track_geometry

_REQUIRE_DEVICE = ContextVar("pbr_require_compact_device", default=False)
_MAX_DEVICE_CHUNK_BYTES = 3 * 1024**3


class _UnsupportedDevice(Exception):
    """The device path cannot represent this geometry or mode layout."""


def _payload(points, receivers, times, receiver_at, sample_rate, geometry):
    from .radiation_moving_geometry_warp import _base_view, _local_inputs

    if _base_view(geometry) is None:
        raise _UnsupportedDevice
    local = _local_inputs(
        points, receivers, times, receiver_at, sample_rate, geometry)
    if local is None:
        raise _UnsupportedDevice
    return local


def _modes(surface, effective_modes):
    from .radiation_track_blocks import _projected_modes

    modes = _projected_modes(surface, effective_modes)
    if (not isinstance(modes, np.ndarray) or modes.ndim != 2
            or modes.shape[1] != len(surface.points)
            or not np.issubdtype(modes.dtype, np.number)):
        raise _UnsupportedDevice
    return np.ascontiguousarray(modes)


def _host_bytes(local, modes, frequencies, samples):
    _, receiver, times, track, _ = local
    output = len(frequencies) * samples
    return (fp64_bytes(receiver.shape, times.shape, track.shape,
                       modes.shape) + 16 * modes.size + 48 * output)


def _device_bytes(local, nodes, frequencies, samples):
    points, receiver, times, track, _ = local
    shape = (nodes, samples)
    blocks = (nodes + 63) // 64
    output = len(frequencies) * samples
    packed = fp64_bytes(track.shape, points.shape, receiver.shape,
                        times.shape, (len(frequencies),), (nodes,))
    geometry = fp64_bytes(shape) * 2 + 4 * nodes * samples
    geometry += fp64_bytes(shape) + fp64_bytes((samples,)) * 2
    modes = 16 * len(frequencies) * nodes
    projection = modes + 16 * output * (1 + blocks)
    return packed + geometry + projection + 32 * output


def _estimate(local, nodes, surface, modes, frequencies, samples):
    return Budget(
        host=_host_bytes(local, modes, frequencies, samples),
        device=_device_bytes(local, nodes, frequencies, samples))


def _within_budget(estimate):
    try:
        estimate.checked()
        return True
    except RuntimeError as error:
        if "budget exceeded" not in str(error):
            raise
        return False


def _node_limit(local, surface, modes, frequencies, samples):
    """Pick a conservative block size within chunk and operation budgets."""
    nodes = min(len(surface.points), 4096)
    while nodes:
        estimate = _estimate(local, nodes, surface, modes, frequencies, samples)
        if (estimate.device <= _MAX_DEVICE_CHUNK_BYTES
                and _within_budget(estimate)):
            return nodes
        nodes //= 2
    estimate = _estimate(local, 1, surface, modes, frequencies, samples)
    raise RuntimeError(
        "moving radiation surface backend=warp device=cuda "
        f"budget=device_bytes={estimate.device},host_bytes={estimate.host}; "
        "reason=no node block fits the configured budget")


def _is_cuda_error(error):
    message = str(error).lower()
    markers = (
        "requires cuda", "cuda unavailable", "cuda is not available",
        "cuda driver", "no kernel image", "warp cuda",
        "device capability", "cuda initialization",
        "cuda device", "no cuda devices", "cuda error",
    )
    return any(marker in message for marker in markers)


def _fallback_error(error):
    if isinstance(error, ValueError):
        return str(error) == "moving device geometry inputs are invalid"
    return False


def _runtime():
    return radiation_device._load_runtime()[0]


def _fallback(error):
    if isinstance(error, _UnsupportedDevice):
        return True
    if _is_cuda_error(error):
        return False
    return isinstance(error, (RuntimeError, ValueError)) and _fallback_error(
        error)


def _project_chunk(surface, modes, frequencies, times, receivers, receiver_at,
                   sample_rate, track_geometry, first, last):
    track, _handle = radiation_geometry_device.project_moving_device(
        surface.points[first:last], receivers, times, receiver_at, sample_rate,
        track_geometry, frequencies, surface.weights[first:last],
        modes[:, first:last], full_modes=False)
    if track.shape != (len(frequencies), len(times)):
        raise _UnsupportedDevice
    return track


def _accumulate(surface, modes, frequencies, times, receiver_at,
                sample_rate, receivers, track_geometry, block, device, torch):
    shape = (len(frequencies), len(times))
    real = torch.zeros(shape, dtype=torch.float64, device=device)
    imag = torch.zeros_like(real)
    for first in range(0, len(surface.points), block):
        last = min(first + block, len(surface.points))
        track = _project_chunk(
            surface, modes, frequencies, times, receivers, receiver_at,
            sample_rate, track_geometry, first, last)
        real.add_(track.real)
        imag.add_(track.imag)
    return real, imag


def _enabled(track_geometry, effective_modes):
    return track_geometry is not None and effective_modes is not None


def _project_supported(surface, frequencies, receivers, receiver_at,
                       sample_rate, times, track_geometry, effective_modes):
    local = _payload(
        surface.points, receivers, times, receiver_at, sample_rate,
        track_geometry)
    modes = _modes(surface, effective_modes)
    limit = _node_limit(local, surface, modes, frequencies, len(times))
    torch = _runtime()
    return _project_device(
        surface, modes, frequencies, times, receiver_at, sample_rate,
        receivers, track_geometry, limit, torch)


def _project_device(surface, modes, frequencies, times, receiver_at,
                    sample_rate, receivers, track_geometry, limit, torch):
    device = torch.device("cuda", torch.cuda.current_device())
    with torch.cuda.device(device):
        real, imag = _accumulate(
            surface, modes, frequencies, times, receiver_at, sample_rate,
            receivers, track_geometry, limit, device, torch)
        stream = torch.cuda.current_stream(device)
        track = radiation_device.DeviceGainTrack(
            real, imag, real.shape, device, stream, "diagonal")
        out = track.to_host()
    return _finite_or_none(out)


def _finite_or_none(out):
    return out if np.all(np.isfinite(out)) else None


def project_moving_surface(surface, frequencies, receivers, receiver_at,
                           sample_rate, times, track_geometry,
                           effective_modes):
    """Return unscaled gains, or None to retain the existing projection path."""
    if not _enabled(track_geometry, effective_modes):
        return None
    return _project_or_fallback(
        surface, frequencies, receivers, receiver_at, sample_rate, times,
        track_geometry, effective_modes, _REQUIRE_DEVICE.get())


def _project_or_fallback(surface, frequencies, receivers, receiver_at,
                         sample_rate, times, track_geometry, effective_modes,
                         required=False):
    try:
        out = _project_supported(
            surface, frequencies, receivers, receiver_at, sample_rate, times,
            track_geometry, effective_modes)
        return _required_output(out, required)
    except (_UnsupportedDevice, RuntimeError, ValueError,
            ImportError, OSError) as error:
        if (_is_cuda_error(error) or "budget exceeded" in str(error)
                or isinstance(error, (ImportError, OSError))):
            budget = (f" budget={error!s};" if "budget exceeded" in str(error)
                      else "")
            raise RuntimeError(
                "moving radiation surface backend=warp device=cuda "
                f"{budget} reason={error!r}") from error
        return _fallback_exception(error, required)


def _required_output(out, required):
    if out is None and required:
        raise _UnsupportedDevice
    return out


def _raise_required(error):
    if _fallback(error):
        raise _UnsupportedDevice from error
    raise error


def _fallback_exception(error, required):
    if required:
        _raise_required(error)
    if not _fallback(error):
        raise error
    return None


@contextmanager
def require_device():
    """Reject compact CPU fallback so the caller can use legacy seams."""
    token = _REQUIRE_DEVICE.set(True)
    try:
        yield
    finally:
        _REQUIRE_DEVICE.reset(token)
