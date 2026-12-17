"""Window-level ragged radiation gain batches with explicit backends."""
from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

import numpy as np

from .radiation_kernel import ABSOLUTE_PHASE, propagation_kernel

@dataclass
class BatchTask:
    """Normalized projection; outputs are ordered exactly like input tasks."""

    frequencies: np.ndarray
    weights: np.ndarray
    modes: np.ndarray
    mode_kind: str
    distances: np.ndarray | None = None
    points: np.ndarray | None = None
    receivers: np.ndarray | None = None
    times: np.ndarray | None = None
    track: np.ndarray | None = None
    sample_rate: float = 1.0
    minimum_distance: float = 0.0
    ratio: float = 0.0
    geometry_kind: int = 0
    source_geometry: object = None
    output: object = None
    name: object = None
    physical_receivers: np.ndarray | None = None

    @property
    def nodes(self):
        return len(self.weights)

    @property
    def samples(self):
        if self.distances is not None:
            return self.distances.shape[0]
        return len(self.times)

    @property
    def rows(self):
        return 1 if self.mode_kind == "frequency" else self.modes.shape[0]

    @property
    def shape(self):
        base = (len(self.frequencies), self.samples)
        return base if self.mode_kind == "frequency" else base + (self.rows,)


def _finite(values, name):
    array = np.asarray(values, dtype=np.float64)
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must be finite")
    return array


def _positions(values, name):
    array = _finite(values, name)
    if array.ndim != 2 or array.shape[1] != 3:
        raise ValueError(f"{name} must have shape (samples or nodes, 3)")
    return np.ascontiguousarray(array)


def _projection(task):
    frequency = _finite(task["frequencies"], "frequencies")
    if frequency.ndim != 1:
        raise ValueError("frequencies must be one-dimensional")
    nodes = len(task["weights"]) if "weights" in task else 0
    weight = _finite(task["weights"], "weights")
    modes = np.asarray(task["modes"])
    if weight.ndim != 1 or modes.ndim != 2 or modes.shape[1] != len(weight):
        raise ValueError("weights and modes must have one column per node")
    if not np.issubdtype(modes.dtype, np.number):
        raise ValueError("modes must be numeric")
    if not np.all(np.isfinite(modes)):
        raise ValueError("modes must be finite")
    kind = task.get("mode_kind")
    if kind is None and task.get("output") is not None:
        kind = "frequency" if np.ndim(task["output"]) == 2 else "shared"
    if kind is None:
        kind = "frequency" if modes.shape[0] == len(frequency) else "shared"
    kind = {"diagonal": "frequency", "full": "shared"}.get(kind, kind)
    if kind not in ("frequency", "shared"):
        raise ValueError("mode_kind must be 'frequency' or 'shared'")
    if kind == "frequency" and modes.shape[0] != len(frequency):
        raise ValueError("frequency modes need one row per frequency")
    return frequency, weight, np.ascontiguousarray(modes), kind


def _output(task, shape, kind):
    output = task.get("output")
    if output is None:
        return None
    if not np.iscomplexobj(output) or output.shape != shape:
        raise ValueError(f"output must be complex with shape {shape}")
    return output


def _distance_task(task, frequency, weight, modes, kind):
    distance = _finite(task["distances"], "distances")
    if distance.ndim != 2 or distance.shape[1] != len(weight):
        raise ValueError("distances must have shape (samples, nodes)")
    minimum = float(task.get("minimum_distance", 0.0))
    if not np.isfinite(minimum) or minimum < 0.0:
        raise ValueError("minimum_distance must be finite and nonnegative")
    distance = np.maximum(distance, minimum)
    if np.any(distance <= 0.0):
        raise ValueError("distances must be strictly positive")
    return BatchTask(frequency, weight, modes, kind, distances=distance,
                     minimum_distance=minimum, output=task.get("output"),
                     name=task.get("name"))


def _geometry_task(task, frequency, weight, modes, kind):
    points = _positions(task["points"], "points")
    if len(points) != len(weight):
        raise ValueError("points and weights need one row per node")
    times = _finite(task["times"], "times")
    if times.ndim != 1:
        raise ValueError("times must be one-dimensional")
    receiver = _receiver(task, times)
    sample_rate = float(task.get("sample_rate", 1.0))
    if not np.isfinite(sample_rate) or sample_rate <= 0.0:
        raise ValueError("sample_rate must be finite and positive")
    minimum = float(task.get("minimum_distance", 0.0))
    if not np.isfinite(minimum) or minimum < 0.0:
        raise ValueError("minimum_distance must be finite and nonnegative")
    common = dict(points=points, receivers=receiver, times=times,
                  sample_rate=sample_rate, minimum_distance=minimum,
                  output=task.get("output"), name=task.get("name"),
                  physical_receivers=receiver)
    if task.get("track_geometry") is None:
        return BatchTask(frequency, weight, modes, kind, geometry_kind=1,
                         **common)
    return _moving_task(task, frequency, weight, modes, kind, common)


def _receiver(task, times):
    if task.get("receiver_track") is not None:
        receiver = _positions(task["receiver_track"], "receiver_track")
    else:
        callback = task.get("receiver_at")
        if not callable(callback):
            raise ValueError("receiver_at or receiver_track is required")
        receiver = _positions(callback(times), "receiver_at positions")
    if receiver.shape != times.shape + (3,):
        raise ValueError("receiver track needs one position per output time")
    return receiver


def _moving_task(task, frequency, weight, modes, kind, common):
    from .radiation_moving_geometry_warp import _local_inputs

    callback = task.get("receiver_at") or (lambda values: common["receivers"])
    local = _local_inputs(
        common["points"], common["receivers"], common["times"], callback,
        common["sample_rate"], task["track_geometry"])
    if local is None:
        raise ValueError("moving batch requires subsonic posed geometry")
    ratio = _bracket_ratio(local[4])
    values = dict(common, receivers=local[1],
                  track=np.ascontiguousarray(local[3]), ratio=ratio,
                  source_geometry=task["track_geometry"])
    return BatchTask(frequency, weight, modes, kind, geometry_kind=2, **values)


def _bracket_ratio(geometry):
    ratio = float(geometry.bracket_bound[0])
    if not np.isfinite(ratio) or ratio < 0.0:
        raise ValueError("moving batch requires a finite root bracket")
    return ratio


def _normalize(task):
    frequency, weight, modes, kind = _projection(task)
    samples = (len(task["distances"]) if "distances" in task else
               len(task["times"]))
    shape = (len(frequency), samples)
    shape = shape if kind == "frequency" else shape + (modes.shape[0],)
    output = _output(task, shape, kind)
    if "distances" in task:
        result = _distance_task(task, frequency, weight, modes, kind)
    else:
        result = _geometry_task(task, frequency, weight, modes, kind)
    result.output = output
    return result


def _reference(task, distance=None):
    if distance is None:
        distance = _reference_distance(task)
    kernel = propagation_kernel(
        distance[None], task.frequencies[:, None, None], ABSOLUTE_PHASE)
    weighted = kernel * task.weights[None, None, :]
    if task.mode_kind == "frequency":
        return np.einsum("fn,ftn->ft", task.modes, weighted)
    return np.einsum("rn,ftn->ftr", task.modes, weighted)


def _reference_distance(task):
    if task.distances is not None:
        return task.distances
    if task.geometry_kind == 1:
        distance = np.linalg.norm(
            task.points[:, None, :] - task.receivers[None, :, :], axis=-1).T
        return np.maximum(distance, task.minimum_distance)
    from .radiation_geometry_warp import cpu_tracked_distance

    return cpu_tracked_distance(
        task.points, task.receivers, task.times,
        lambda values: task.receivers, task.sample_rate,
        task.source_geometry,
        minimum_distance=task.minimum_distance).T


def _require_native_brackets(tasks):
    unsupported = any(
        task.geometry_kind == 2 and task.ratio >= 1.0 for task in tasks)
    if unsupported:
        raise RuntimeError("moving batch requires a subsonic root bracket")


def _metrics(tasks, values, backend, started, device=None):
    result = dict(backend=backend, wall_ms=(perf_counter() - started) * 1e3,
                  h2d_bytes=0, cache_hits=0, cache_misses=0,
                  cache_entries=0, cache_bytes=0, cache_evictions=0,
                  tasks=[dict(name=task.name, shape=task.shape)
                          for task in tasks])
    if device is not None:
        result.update(device)
    return result


def execute_window(tasks, *, backend="auto", timings=None,
                   return_metrics=False):
    """Execute ordered ragged tasks, returning complex128 gain arrays.

    Each task requires ``frequencies``, ``weights`` and complex ``modes``.
    Supply either ``distances`` [sample, node], or ``points`` [node, 3],
    ``times`` [sample], and ``receiver_at(times)`` / ``receiver_track``.
    Moving tasks additionally supply a posed ``track_geometry``. Optional
    ``mode_kind`` is ``frequency`` [frequency, sample] (one mode row per
    frequency) or ``shared`` [frequency, sample, row]. Optional complex
    ``output`` receives the returned delta added in place; ``name`` is echoed
    in metrics. All arithmetic is FP64 with absolute phase.

    ``backend`` is ``auto``, ``warp`` or ``numpy``. Auto uses Warp plus the
    existing native travel-bracket solver and raises on backend failure;
    NumPy is available only when explicitly requested. With
    ``return_metrics``, return ``(values, metrics)``; otherwise values only.
    """
    if backend not in ("auto", "warp", "numpy"):
        raise ValueError("backend must be 'auto', 'warp' or 'numpy'")
    started = perf_counter()
    normalized = [_normalize(task) for task in tasks]
    from .radiation_physical_speed import validate_physical_speeds

    speed_metrics = validate_physical_speeds(normalized)
    if backend == "numpy":
        values = [_reference(task) for task in normalized]
        metrics = _metrics(normalized, values, "numpy", started,
                            dict(launch_count=0, h2d_count=0, d2h_count=0))
    else:
        if backend == "warp":
            from .radiation_warp_batch import _run_window
            from .radiation_batch_execute import _failure

            _require_native_brackets(normalized)
            try:
                values, device = _run_window(normalized)
            except (ImportError, OSError, RuntimeError, ValueError) as error:
                raise _failure(normalized, "warp", error) from error
        else:
            from .radiation_batch_execute import run_auto

            values, device = run_auto(normalized)
        backend_name = "warp" if device.get("launch_count") else (
            "native" if device.get("native_tasks") else "numpy")
        metrics = _metrics(normalized, values, backend_name, started, device)
    metrics.update(speed_metrics)
    for task, value in zip(normalized, values):
        if task.output is not None:
            task.output += value
    if timings is not None:
        timings.clear()
        timings.update(metrics)
    return (values, metrics) if return_metrics else values
