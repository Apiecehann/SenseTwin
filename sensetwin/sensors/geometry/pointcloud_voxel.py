"""CPU reference for deterministic world-space voxel-mean reduction."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class VoxelMeanData:
    """Voxel means with internal per-cell counts for parity checks."""

    xyz: np.ndarray
    rgb: np.ndarray
    source_ids: np.ndarray
    counts: np.ndarray


def validate_leaf(leaf_size_m: float) -> float:
    """Return a finite positive voxel edge length in metres."""
    leaf = float(leaf_size_m)
    if not np.isfinite(leaf) or leaf <= 0.0:
        raise ValueError("voxel leaf size must be positive and finite")
    return leaf


def voxel_mean(
    xyz: np.ndarray,
    rgb: np.ndarray,
    source_ids: np.ndarray,
    leaf_size_m: float,
) -> VoxelMeanData:
    """Merge points by stable lexicographic XYZ keys using float32 sums."""
    leaf = validate_leaf(leaf_size_m)
    points = np.asarray(xyz, dtype=np.float32)
    if points.shape[0] == 0:
        return _empty(points)
    keys, order = _ordered_keys(points, leaf)
    return _reduce(points, rgb, source_ids, keys, order)


def _empty(points: np.ndarray) -> VoxelMeanData:
    return VoxelMeanData(
        np.zeros((0, 3), dtype=np.float32),
        np.zeros((0, 3), dtype=np.uint8),
        np.zeros((0,), dtype=np.uint8),
        np.zeros((0,), dtype=np.uint32),
    )


def _ordered_keys(
    points: np.ndarray, leaf: float,
) -> tuple[np.ndarray, np.ndarray]:
    scaled = points * (np.float32(1.0) / np.float32(leaf))
    nearest = np.rint(scaled)
    tolerance = (
        8 * np.finfo(np.float32).eps * np.maximum(1.0, np.abs(scaled))
    )
    stable = np.where(np.abs(scaled - nearest) <= tolerance, nearest, scaled)
    cells = np.floor(stable).astype(np.int64)
    shifted = cells - cells.min(axis=0)
    spans = shifted.max(axis=0) + 1
    keys = shifted[:, 0] + spans[0] * (
        shifted[:, 1] + spans[1] * shifted[:, 2]
    )
    order = np.argsort(keys, kind="stable")
    return keys, order


def _reduce(
    points: np.ndarray, rgb: np.ndarray, source_ids: np.ndarray,
    keys: np.ndarray, order: np.ndarray,
) -> VoxelMeanData:
    sorted_points = points[order]
    sorted_rgb = np.asarray(rgb, dtype=np.float32)[order]
    sorted_source = np.asarray(source_ids, dtype=np.uint8)[order]
    sorted_keys = keys[order]
    starts = _group_starts(sorted_keys)
    counts = _counts(starts, sorted_keys.shape[0])
    xyz = np.add.reduceat(sorted_points, starts, axis=0) / counts[:, None]
    color = np.add.reduceat(sorted_rgb, starts, axis=0) / counts[:, None]
    rounded = np.clip(np.rint(color), 0, 255).astype(np.uint8)
    return VoxelMeanData(
        xyz.astype(np.float32), rounded, sorted_source[starts],
        counts.astype(np.uint32),
    )


def _group_starts(keys: np.ndarray) -> np.ndarray:
    changes = np.empty(keys.shape[0], dtype=bool)
    changes[0] = True
    changes[1:] = keys[1:] != keys[:-1]
    return np.flatnonzero(changes)


def _counts(starts: np.ndarray, size: int) -> np.ndarray:
    return np.diff(np.append(starts, size)).astype(np.uint32)
