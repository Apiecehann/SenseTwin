"""GPU farthest-point sampling across independent environment clouds."""

from __future__ import annotations

from collections.abc import Sequence
from threading import Lock
from typing import Any, Literal

import numpy as np

BATCH_LIMIT = 64
_BATCH_FN = None
_BATCH_LOCK = Lock()


def farthest_point_sample_batch(
    pointclouds: Sequence[np.ndarray],
    num_points: int,
    *,
    seed: int = 0,
    batch_limit: int = BATCH_LIMIT,
    backend: Literal["cuda", "reference"] = "cuda",
) -> tuple[np.ndarray, ...]:
    """Samples clouds on CUDA, or on CPU only when reference is explicit."""
    count = int(num_points)
    _validate_sizes(count, batch_limit, backend)
    if backend == "reference":
        return tuple(
            _reference_sample(xyz, count, seed) for xyz in pointclouds
        )
    _require_cuda()
    output: list[np.ndarray] = []
    for start in range(0, len(pointclouds), int(batch_limit)):
        chunk = pointclouds[start : start + int(batch_limit)]
        output.extend(_sample_chunk(chunk, count, seed))
    return tuple(output)


def _validate_sizes(count: int, batch_limit: int, backend: str) -> None:
    if count < 1 or int(batch_limit) < 1:
        raise ValueError("num_points and batch_limit must be positive")
    if backend not in {"cuda", "reference"}:
        raise ValueError("backend must be 'cuda' or 'reference'")


def _sample_chunk(
    pointclouds: Sequence[np.ndarray], count: int, seed: int,
) -> list[np.ndarray]:
    prepared, mappings, eligible = _prepare_chunk(pointclouds, count, seed)
    output = [
        np.zeros((count if len(xyz) else 0,), dtype=np.int64)
        for xyz in pointclouds
    ]
    sampled = _gpu_sample(prepared, eligible, count)
    _apply_sampled(output, eligible, mappings, sampled)
    _fill_short_clouds(output, pointclouds, eligible, count, seed)
    return output


def _apply_sampled(
    output: list[np.ndarray], eligible: Sequence[int],
    mappings: Sequence[np.ndarray | None],
    sampled: Sequence[np.ndarray],
) -> None:
    for index, local_indices in zip(eligible, sampled, strict=True):
        mapping = mappings[index]
        if mapping is not None:
            local_indices = mapping[local_indices]
        output[index] = local_indices


def _fill_short_clouds(
    output: list[np.ndarray], pointclouds: Sequence[np.ndarray],
    eligible: Sequence[int], count: int, seed: int,
) -> None:
    for index in eligible:
        xyz = pointclouds[index]
        if np.asarray(xyz).shape[0] <= count:
            output[index] = _short_cloud_indices(xyz, count, seed)


def _short_cloud_indices(xyz: np.ndarray, count: int, seed: int) -> np.ndarray:
    size = int(np.asarray(xyz).shape[0])
    rng = np.random.default_rng(seed)
    padding = rng.choice(size, size=count - size, replace=True)
    return np.concatenate([np.arange(size, dtype=np.int64), padding])


def _prepare_chunk(
    pointclouds: Sequence[np.ndarray], count: int, seed: int,
) -> tuple[list[np.ndarray], list[np.ndarray | None], list[int]]:
    prepared: list[np.ndarray] = []
    mappings: list[np.ndarray | None] = []
    eligible: list[int] = []
    for index, xyz in enumerate(pointclouds):
        points = np.asarray(xyz, dtype=np.float32)
        if points.shape[0] == 0:
            prepared.append(points)
            mappings.append(None)
            continue
        pooled, mapping = _prepool(points, count, seed)
        prepared.append(pooled)
        mappings.append(mapping)
        eligible.append(index)
    return prepared, mappings, eligible


def _needs_prepool(points: np.ndarray, count: int) -> bool:
    return points.shape[0] >= 512 and count >= 128 and points.shape[0] > count


def _prepool(
    points: np.ndarray, count: int, seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    limit = max(24000, count * 8)
    if not _needs_prepool(points, count) or points.shape[0] <= limit:
        return points, np.arange(points.shape[0], dtype=np.int64)
    rng = np.random.default_rng(seed)
    selected = rng.choice(
        points.shape[0],
        size=limit,
        replace=False,
    )
    return points[selected], selected.astype(np.int64)


def _gpu_sample(
    prepared: Sequence[np.ndarray], eligible: Sequence[int], count: int,
) -> list[np.ndarray]:
    if not eligible:
        return []
    try:
        points, valid = _padded_batch(prepared, eligible)
        selected_host = _run_batch(points, valid, count)
    except Exception as error:
        raise RuntimeError(
            f"FPS CUDA backend: GPU execution failed: {error}"
        ) from error
    return [selected_host[index] for index in eligible]


def _padded_batch(
    prepared: Sequence[np.ndarray], eligible: Sequence[int],
) -> tuple[np.ndarray, np.ndarray]:
    maximum = max(prepared[index].shape[0] for index in eligible)
    points = np.zeros((len(prepared), maximum, 3), dtype=np.float32)
    valid = np.zeros((len(prepared), maximum), dtype=np.bool_)
    for index in eligible:
        cloud = prepared[index]
        points[index, : cloud.shape[0]] = cloud
        valid[index, : cloud.shape[0]] = True
    return points, valid


def _run_batch(
    points: np.ndarray, valid: np.ndarray, count: int,
) -> np.ndarray:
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
        selected = _batch_function()(device_points, device_valid, int(count))
        return selected.cpu().numpy()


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
                centroid = points.sum(dim=1) / counts[:, None]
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


def _require_cuda() -> None:
    torch = _import_torch()
    try:
        available = bool(torch.cuda.is_available())
    except Exception as error:
        raise RuntimeError(
            f"FPS CUDA backend: CUDA probe failed: {error}"
        ) from error
    if not available:
        raise RuntimeError(
            "FPS CUDA backend: CUDA is unavailable; "
            "pass backend='reference' for CPU sampling"
        )


def _import_torch() -> Any:
    try:
        import torch

        return torch
    except Exception as error:
        raise RuntimeError(
            f"FPS CUDA backend: torch import failed: {error}"
        ) from error


def _reference_sample(xyz: np.ndarray, count: int, seed: int) -> np.ndarray:
    points = np.asarray(xyz, dtype=np.float32)
    size = int(points.shape[0])
    if size == 0 or count <= 0:
        return np.zeros((0,), dtype=np.int64)
    if size <= count:
        return _short_cloud_indices(xyz, count, seed)
    pooled, mapping = _cpu_pool(points, count, seed)
    return mapping[_reference_full(pooled, count)]


def _cpu_pool(
    points: np.ndarray, count: int, seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    limit = max(4096, count * 4)
    if points.shape[0] <= limit:
        mapping = np.arange(points.shape[0], dtype=np.int64)
        return points, mapping
    rng = np.random.default_rng(seed)
    pool = rng.choice(points.shape[0], size=limit, replace=False)
    return points[pool], pool.astype(np.int64)


def _reference_full(points: np.ndarray, count: int) -> np.ndarray:
    selected = np.empty(count, dtype=np.int64)
    dists = np.full(points.shape[0], np.inf, dtype=np.float32)
    centroid = points.mean(axis=0, keepdims=True)
    current = int(np.argmax(np.sum((points - centroid) ** 2, axis=-1)))
    for index in range(count):
        selected[index] = current
        diff = points - points[current]
        distance = np.einsum("ij,ij->i", diff, diff)
        dists = np.minimum(dists, distance)
        current = int(np.argmax(dists))
    return selected
