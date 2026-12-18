"""One-launch persistent Warp kernel for batched FPS."""

from __future__ import annotations

from typing import Any

import warp as wp


@wp.func
def _centroid(
    points: wp.array2d[wp.vec3f],
    valid: wp.array2d[wp.bool],
    cloud: int,
    size: int,
) -> tuple[wp.vec3, int]:
    centroid = wp.vec3(0.0)
    valid_count = int(0)
    for i in range(size):
        if valid[cloud, i]:
            centroid = centroid + points[cloud, i]
            valid_count += 1
    return centroid, valid_count


@wp.func
def _initial_index(
    points: wp.array2d[wp.vec3f],
    valid: wp.array2d[wp.bool],
    cloud: int,
    size: int,
    centroid: wp.vec3,
) -> int:
    best = float(-1.0)
    current = int(0)
    for i in range(size):
        if valid[cloud, i]:
            delta = points[cloud, i] - centroid
            score = wp.dot(delta, delta)
            current = wp.where(score > best, i, current)
            best = wp.max(best, score)
    return current


@wp.func
def _next_index(
    points: wp.array2d[wp.vec3f],
    valid: wp.array2d[wp.bool],
    distances: wp.array[float],
    cloud: int,
    size: int,
    offset: int,
    chosen: wp.vec3,
) -> int:
    best = float(-1.0)
    next_index = int(0)
    for i in range(size):
        if valid[cloud, i]:
            delta = points[cloud, i] - chosen
            distance = wp.dot(delta, delta)
            previous = distances[offset + i]
            updated = wp.min(distance, previous)
            distances[offset + i] = updated
            next_index = wp.where(updated > best, i, next_index)
            best = wp.max(best, updated)
    return next_index


@wp.func
def _initialize_distances(
    distances: wp.array[float],
    offset: int,
    size: int,
) -> None:
    for i in range(size):
        distances[offset + i] = 1.0e30


@wp.func
def _fill_zero(
    selected: wp.array[wp.int64],
    cloud: int,
    count: int,
) -> None:
    for step in range(count):
        selected[cloud * count + step] = wp.int64(0)


@wp.func
def _selection_loop(
    points: wp.array2d[wp.vec3f],
    valid: wp.array2d[wp.bool],
    distances: wp.array[float],
    selected: wp.array[wp.int64],
    cloud: int,
    size: int,
    offset: int,
    count: int,
    current: int,
) -> None:
    for step in range(count):
        selected[cloud * count + step] = wp.int64(current)
        chosen = points[cloud, current]
        current = _next_index(
            points, valid, distances, cloud, size, offset, chosen,
        )


@wp.kernel(enable_backward=False, module="unique")
def fps_persistent(
    points: wp.array2d[wp.vec3f],
    valid: wp.array2d[wp.bool],
    count: int,
    selected: wp.array[wp.int64],
    distances: wp.array[float],
) -> None:
    cloud = wp.tid()
    if cloud >= points.shape[0]:
        return
    size = points.shape[1]
    offset = cloud * size
    _initialize_distances(distances, offset, size)
    centroid, valid_count = _centroid(points, valid, cloud, size)
    if valid_count == 0:
        _fill_zero(selected, cloud, count)
        return
    centroid = centroid / float(valid_count)
    current = _initial_index(points, valid, cloud, size, centroid)
    _selection_loop(
        points, valid, distances, selected, cloud, size, offset,
        count, current,
    )


def fps_batch_function() -> Any:
    """Return the persistent Warp launcher without a native build step."""
    return _launch


def _launch(points: Any, valid: Any, count: int) -> Any:
    import torch

    wp.init()
    batch, size = points.shape[:2]
    selected = torch.empty(
        (batch, count),
        dtype=torch.int64,
        device=points.device,
    )
    if batch == 0 or size == 0 or count == 0:
        return selected
    warp_points = wp.from_torch(points, dtype=wp.vec3f)
    warp_valid = wp.from_torch(valid, dtype=wp.bool)
    warp_selected = wp.from_torch(selected.view(-1), dtype=wp.int64)
    distances = wp.empty(
        (batch * size,),
        dtype=float,
        device=warp_points.device,
    )
    stream = wp.stream_from_torch(torch.cuda.current_stream(points.device))
    wp.launch(
        fps_persistent,
        dim=batch,
        inputs=[warp_points, warp_valid, count],
        outputs=[warp_selected, distances],
        device=warp_points.device,
        stream=stream,
    )
    return selected
