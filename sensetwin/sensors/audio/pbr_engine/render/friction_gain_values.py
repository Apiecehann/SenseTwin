"""Shared materialization for one flattened multi-channel gain batch."""
from __future__ import annotations

import numpy as np

from .friction_gains import _BatchGains

_TASK_BATCH_BYTES = 128 * 1024**2
_TASK_WORK_BYTES = 3 * 1024**3


def materialize_window_gains_with_values(requests):
    """Submit all requests together and materialize in-place outputs."""
    execute_gain_requests(requests)
    return materialize_window_requests(requests)


def execute_gain_requests(requests):
    """Submit bounded flattened batches without crossing int32 offsets."""
    from ..physics.radiation_batch import execute_window

    pending = [request for request in requests
               if isinstance(request, _BatchGains) and request.tasks]
    chunk, size, work = [], 0, 0
    for request in pending:
        for task in request.tasks:
            task_bytes, task_work = _task_bytes(task)
            if chunk and (size + task_bytes > _TASK_BATCH_BYTES
                          or work + task_work > _TASK_WORK_BYTES):
                execute_window(chunk)
                chunk, size, work = [], 0, 0
            chunk.append(task)
            size += task_bytes
            work += task_work
    if chunk:
        execute_window(chunk)


def _task_bytes(task):
    arrays = [task["modes"], task["weights"], task["frequencies"]]
    if "distances" in task:
        arrays.append(task["distances"])
    else:
        arrays.extend((task["points"], task["times"]))
        receiver = task.get("receiver_track")
        arrays.append(receiver if receiver is not None
                      else np.empty((len(task["times"]), 3)))
        track = task.get("track_geometry")
        arrays.append(np.asarray(getattr(track, "pose", ())))
    host = sum(np.asarray(value).nbytes for value in arrays)
    samples = (task["distances"].shape[0] if "distances" in task
               else len(task["times"]))
    nodes = len(task["weights"])
    frequencies = len(task["frequencies"])
    rows = 1 if task.get("mode_kind") == "frequency" else len(task["modes"])
    blocks = (nodes + 63) // 64
    output = frequencies * samples * rows
    work = 16 * output * (blocks + 1)
    if "distances" not in task:
        work += 8 * nodes * samples
    return host, work


def materialize_window_requests(requests):
    """Trim and scale requests after their task outputs were populated."""
    return [request.materialize() if isinstance(request, _BatchGains)
            else request for request in requests]
