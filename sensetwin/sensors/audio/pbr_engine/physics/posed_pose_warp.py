"""FP64 Warp sampling of fixed-grid component pose tracks."""
from __future__ import annotations

import numpy as np

from .posed_track import _snap_samples, pose_at as _cpu_pose_at

_MIN_GPU_ELEMENTS = 1024
_RUNTIME = None


def _import_runtime():
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("torch.cuda.is_available() is False")
    import warp as wp
    if wp.get_cuda_device_count() < 1:
        raise RuntimeError("Warp reports no CUDA devices")
    from . import posed_pose_warp_kernels as kernels
    return torch, wp, kernels


def _load_runtime():
    """Load the required CUDA runtime without caching unavailable states."""
    global _RUNTIME
    if _RUNTIME is None:
        try:
            _RUNTIME = _import_runtime()
        except (ImportError, OSError, RuntimeError) as error:
            raise RuntimeError(
                "pose sampling backend=warp device=cuda "
                f"unavailable; reason={error!r}") from error
    return _RUNTIME


def _track(values):
    track = np.asarray(values, dtype=np.float64)
    if track.ndim != 2 or track.shape[1] != 7:
        raise ValueError("component poses must have shape (n_samples, 7)")
    if not len(track):
        raise ValueError("pose tracks need at least one sample")
    return np.ascontiguousarray(track)


def _inputs(track, times, sample_rate):
    track = _track(track)
    samples = _snap_samples(np.asarray(times, dtype=np.float64) * sample_rate)
    return track, np.ascontiguousarray(samples.reshape(-1)), samples.shape


def _fixed(track):
    return len(track) == 1 or bool(np.all(track == track[0]))


def _eligible(sample_count, fixed, limit):
    return sample_count > 0 and sample_count >= limit and not fixed


def _device_array(wp, device, values):
    return wp.array(values, dtype=wp.float64, device=device)


def _gpu_pose_at(runtime, track, samples, shape):
    torch, wp, kernels = runtime
    device = wp.get_device(f"cuda:{torch.cuda.current_device()}")
    track_wp = _device_array(wp, device, track)
    samples_wp = _device_array(wp, device, samples)
    count = len(samples)
    position_wp = wp.empty((count, 3), dtype=wp.float64, device=device)
    quaternion_wp = wp.empty((count, 4), dtype=wp.float64, device=device)
    wp.launch(kernels.sample_poses, dim=count,
              inputs=[track_wp, samples_wp, position_wp, quaternion_wp],
              device=device)
    wp.synchronize()
    position = position_wp.numpy().reshape(shape + (3,))
    quaternion = quaternion_wp.numpy().reshape(shape + (4,))
    return position, quaternion


def _runtime_for(sample_count, track, limit):
    if not _eligible(sample_count, _fixed(track), limit):
        return None
    try:
        runtime = _load_runtime()
    except (ImportError, OSError, RuntimeError) as error:
        raise RuntimeError(
            "pose sampling backend=warp device=cuda "
            f"unavailable; reason={error!r}") from error
    if runtime is None:
        raise RuntimeError(
            "pose sampling backend=warp device=cuda "
            "unavailable; reason=runtime loader returned no runtime")
    return runtime


def pose_at(track, times, sample_rate, *, min_elements=None, backend="auto"):
    """Sample poses on a uniform grid with required CUDA for eligible work.

    Small, empty and constant-whole-track workloads use the CPU reference.
    ``backend='numpy'`` explicitly selects that reference; unavailable CUDA
    otherwise raises instead of silently changing numerical backends.
    """
    if backend not in ("auto", "warp", "numpy"):
        raise ValueError("backend must be 'auto', 'warp' or 'numpy'")
    track, samples, shape = _inputs(track, times, sample_rate)
    limit = _MIN_GPU_ELEMENTS if min_elements is None else min_elements
    if backend == "numpy":
        return _cpu_pose_at(track, times, sample_rate)
    runtime = _runtime_for(len(samples), track, limit)
    if runtime is None:
        return _cpu_pose_at(track, times, sample_rate)
    try:
        return _gpu_pose_at(runtime, track, samples, shape)
    except (ImportError, OSError, RuntimeError, ValueError) as error:
        raise RuntimeError(
            "pose sampling backend=warp device=cuda "
            f"failed; reason={error!r}") from error
