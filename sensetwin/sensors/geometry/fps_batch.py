"""GPU farthest-point sampling across independent environment clouds."""

from __future__ import annotations

from collections.abc import Sequence
from threading import Lock
from typing import Any

import numpy as np

from sensetwin.sensors.geometry.geometry_3d import (
    farthest_point_sample,
)

BATCH_LIMIT = 64
_BATCH_FN = None
_BATCH_LOCK = Lock()


def farthest_point_sample_batch(
    pointclouds: Sequence[np.ndarray],
    num_points: int,
    *,
    seed: int = 0,
    batch_limit: int = BATCH_LIMIT,
) -> tuple[np.ndarray, ...]:
    """Samples multiple clouds while sharing each GPU launch batch."""
    count = int(num_points)
    if count < 1:
        raise ValueError("num_points must be positive")
    if int(batch_limit) < 1:
        raise ValueError("batch_limit must be positive")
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
    prepared: list[np.ndarray] = []
    mappings: list[np.ndarray | None] = []
    eligible: list[int] = []
    for index, xyz in enumerate(pointclouds):
        points = np.asarray(xyz, dtype=np.float32)
        if points.shape[0] >= 512 and count >= 128 and points.shape[0] > count:
            pooled, mapping = _prepool(points, count, seed)
            prepared.append(pooled)
            mappings.append(mapping)
            eligible.append(index)
            continue
        prepared.append(points)
        mappings.append(None)
    output = [np.zeros((count,), dtype=np.int64) for _ in pointclouds]
    sampled = _gpu_sample(prepared, eligible, count)
    if sampled is None:
        return [
            farthest_point_sample(xyz, count, seed=seed)
            for xyz in pointclouds
        ]
    for index, local_indices in zip(eligible, sampled, strict=True):
        mapping = mappings[index]
        output[index] = (
            local_indices
            if mapping is None
            else mapping[local_indices]
        )
    for index, xyz in enumerate(pointclouds):
        if index not in eligible:
            output[index] = farthest_point_sample(
                xyz,
                count,
                seed=seed,
            )
    return output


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
    try:
        import torch

        maximum = max(prepared[index].shape[0] for index in eligible)
        points = np.zeros((len(prepared), maximum, 3), dtype=np.float32)
        valid = np.zeros((len(prepared), maximum), dtype=np.bool_)
        eligible_set = set(eligible)
        for index, cloud in enumerate(prepared):
            if index in eligible_set:
                points[index, : cloud.shape[0]] = cloud
                valid[index, : cloud.shape[0]] = True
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
            selected_host = selected.cpu().numpy()
    except Exception:
        return None
    return [
        selected_host[index].astype(np.int64, copy=False)
        for index in eligible
    ]


def _batch_function() -> Any:
    global _BATCH_FN
    if _BATCH_FN is not None:
        return _BATCH_FN
    with _BATCH_LOCK:
        if _BATCH_FN is None:
            import torch

            @torch.jit.script
            def fps_batch(
                points: torch.Tensor,
                valid: torch.Tensor,
                count: int,
            ) -> torch.Tensor:
                batch = points.shape[0]
                size = points.shape[1]
                selected = torch.empty(
                    (batch, count),
                    dtype=torch.int64,
                    device=points.device,
                )
                dists = torch.full(
                    (batch, size),
                    1e30,
                    dtype=torch.float32,
                    device=points.device,
                )
                counts = valid.sum(dim=1)
                centroid = (
                    points.sum(dim=1) / counts[:, None]
                )
                difference = points - centroid[:, None, :]
                initial = (difference * difference).sum(dim=-1)
                current = torch.argmax(
                    torch.where(
                        valid,
                        initial,
                        torch.full_like(initial, -1.0),
                    ),
                    dim=1,
                )
                for index in range(count):
                    selected[:, index] = current
                    gather = current[:, None, None].expand(
                        batch,
                        1,
                        3,
                    )
                    chosen = points.gather(1, gather)
                    diff = points - chosen
                    distance = (diff * diff).sum(dim=-1)
                    dists = torch.minimum(dists, distance)
                    dists = torch.where(
                        valid,
                        dists,
                        torch.full_like(dists, -1.0),
                    )
                    current = torch.argmax(dists, dim=1)
                return selected

            _BATCH_FN = fps_batch
    return _BATCH_FN


def _cuda_available() -> bool:
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:
        return False
