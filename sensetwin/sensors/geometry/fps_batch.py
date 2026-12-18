"""GPU farthest-point sampling across independent environment clouds."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from sensetwin.sensors.geometry.fps_cuda import fps_batch_function
from sensetwin.sensors.geometry.geometry_3d import (
    farthest_point_sample,
)

BATCH_LIMIT = 64


def farthest_point_sample_batch(
    pointclouds: Sequence[np.ndarray],
    num_points: int,
    *,
    seed: int = 0,
    batch_limit: int = BATCH_LIMIT,
) -> tuple[np.ndarray, ...]:
    """Samples multiple clouds while sharing each GPU launch batch."""
    count = int(num_points)
    _validate_sizes(count, batch_limit)
    if not _cuda_available():
        return tuple(
            farthest_point_sample(xyz, count, seed=seed)
            for xyz in pointclouds
        )
    output: list[np.ndarray] = []
    for start in range(0, len(pointclouds), int(batch_limit)):
        chunk = pointclouds[start : start + int(batch_limit)]
        output.extend(_sample_chunk(chunk, count, seed))
    return tuple(output)


def _sample_chunk(
    pointclouds: Sequence[np.ndarray],
    count: int,
    seed: int,
) -> list[np.ndarray]:
    prepared, mappings, eligible = _prepare_clouds(
        pointclouds,
        count,
        seed,
    )
    output = [np.zeros((count,), dtype=np.int64) for _ in pointclouds]
    sampled = _gpu_sample(prepared, eligible, count)
    if sampled is None:
        return _serial_chunk(pointclouds, count, seed)
    _apply_sampled(output, eligible, mappings, sampled)
    _fill_ineligible(output, pointclouds, eligible, count, seed)
    return output


def _validate_sizes(count: int, batch_limit: int) -> None:
    if count < 1:
        raise ValueError("num_points must be positive")
    if int(batch_limit) < 1:
        raise ValueError("batch_limit must be positive")


def _serial_chunk(
    pointclouds: Sequence[np.ndarray],
    count: int,
    seed: int,
) -> list[np.ndarray]:
    return [
        farthest_point_sample(xyz, count, seed=seed)
        for xyz in pointclouds
    ]


def _prepare_clouds(
    pointclouds: Sequence[np.ndarray],
    count: int,
    seed: int,
) -> tuple[list[np.ndarray], list[np.ndarray | None], list[int]]:
    prepared: list[np.ndarray] = []
    mappings: list[np.ndarray | None] = []
    eligible: list[int] = []
    for index, xyz in enumerate(pointclouds):
        points, mapping, use_gpu = _prepare_cloud(xyz, count, seed)
        prepared.append(points)
        mappings.append(mapping)
        if use_gpu:
            eligible.append(index)
    return prepared, mappings, eligible


def _prepare_cloud(
    xyz: np.ndarray,
    count: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray | None, bool]:
    points = np.asarray(xyz, dtype=np.float32)
    if points.shape[0] < 512 or count < 128 or points.shape[0] <= count:
        return points, None, False
    pooled, mapping = _prepool(points, count, seed)
    return pooled, mapping, True


def _apply_sampled(
    output: list[np.ndarray],
    eligible: Sequence[int],
    mappings: Sequence[np.ndarray | None],
    sampled: Sequence[np.ndarray],
) -> None:
    for index, local_indices in zip(eligible, sampled, strict=True):
        mapping = mappings[index]
        output[index] = (
            local_indices
            if mapping is None
            else mapping[local_indices]
        )


def _fill_ineligible(
    output: list[np.ndarray],
    pointclouds: Sequence[np.ndarray],
    eligible: Sequence[int],
    count: int,
    seed: int,
) -> None:
    for index, xyz in enumerate(pointclouds):
        if index not in eligible:
            output[index] = farthest_point_sample(xyz, count, seed=seed)


def _prepool(
    points: np.ndarray,
    count: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    limit = max(24000, count * 8)
    if points.shape[0] <= limit:
        return points, np.arange(points.shape[0], dtype=np.int64)
    rng = np.random.default_rng(seed)
    selected = rng.choice(
        points.shape[0],
        size=limit,
        replace=False,
    )
    return points[selected], selected.astype(np.int64)


def _gpu_sample(
    prepared: Sequence[np.ndarray],
    eligible: Sequence[int],
    count: int,
) -> list[np.ndarray] | None:
    if not eligible:
        return []
    points, valid = _padded_batch(prepared, eligible)
    selected_host = _run_batch(points, valid, count)
    if selected_host is None:
        return None
    return _selected_rows(selected_host, eligible)


def _padded_batch(
    prepared: Sequence[np.ndarray],
    eligible: Sequence[int],
) -> tuple[np.ndarray, np.ndarray]:
    maximum = max(prepared[index].shape[0] for index in eligible)
    points = np.zeros((len(prepared), maximum, 3), dtype=np.float32)
    valid = np.zeros((len(prepared), maximum), dtype=np.bool_)
    eligible_set = set(eligible)
    for index, cloud in enumerate(prepared):
        if index in eligible_set:
            points[index, : cloud.shape[0]] = cloud
            valid[index, : cloud.shape[0]] = True
    return points, valid


def _run_batch(
    points: np.ndarray,
    valid: np.ndarray,
    count: int,
) -> np.ndarray | None:
    try:
        import torch

        with torch.no_grad():
            device_points = torch.as_tensor(
                points,
                dtype=torch.float32,
                device="cuda",
            )
            device_valid = torch.as_tensor(
                valid,
                dtype=torch.bool,
                device="cuda",
            )
            selected = _batch_function()(
                device_points,
                device_valid,
                int(count),
            )
            return selected.cpu().numpy()
    except Exception:
        return None


def _selected_rows(
    selected: np.ndarray,
    eligible: Sequence[int],
) -> list[np.ndarray]:
    return [
        selected[index].astype(np.int64, copy=False)
        for index in eligible
    ]


def _batch_function() -> Any:
    return fps_batch_function()


def _cuda_available() -> bool:
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:
        return False
