"""Batch Taxim rendering while preserving per-environment marker grids."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from typing import Any, cast

import numpy as np


def uncached_envs(
    env_ids: Sequence[int],
    step_key: int,
    cache_steps: dict[int, int],
    cache: dict[int, Any],
    cache_modes: dict[int, bool] | None = None,
    return_deformed: bool = True,
) -> tuple[int, ...]:
    """Returns unique requested environments not cached for this step."""
    unique = tuple(dict.fromkeys(int(env) for env in env_ids))
    return tuple(
        env
        for env in unique
        if step_key < 0
        or cache_steps.get(env) != step_key
        or env not in cache
        or (
            cache_modes is not None
            and cache_modes.get(env, True) != return_deformed
        )
    )


def group_by_flow_shape(
    flows_mm: Sequence[np.ndarray],
) -> tuple[tuple[int, ...], ...]:
    """Groups indices whose marker-flow arrays share one shape."""
    groups: defaultdict[tuple[int, ...], list[int]] = defaultdict(list)
    for index, flow in enumerate(flows_mm):
        groups[tuple(np.shape(flow))].append(index)
    return tuple(tuple(indices) for indices in groups.values())


def render_batches(
    taxim: Any | None,
    depths_m: Sequence[np.ndarray],
    flows_mm: Sequence[np.ndarray],
    *,
    pre_deformed: bool,
    return_deformed: bool = True,
    allow_reference_rgb: bool = False,
) -> tuple[tuple[np.ndarray, ...], tuple[np.ndarray, ...]]:
    """Render calibrated batches; pseudo-RGB requires explicit reference mode."""
    _check_batch_size(len(depths_m), len(flows_mm))
    return _render_all(
        taxim,
        depths_m,
        flows_mm,
        pre_deformed=pre_deformed,
        return_deformed=return_deformed,
        allow_reference_rgb=allow_reference_rgb,
    )


def _check_batch_size(depth_count: int, flow_count: int) -> None:
    if depth_count != flow_count:
        raise ValueError("depths and marker flows must have equal batch size")


def _render_all(
    taxim: Any | None,
    depths_m: Sequence[np.ndarray],
    flows_mm: Sequence[np.ndarray],
    *,
    pre_deformed: bool,
    return_deformed: bool,
    allow_reference_rgb: bool = False,
) -> tuple[tuple[np.ndarray, ...], tuple[np.ndarray, ...]]:
    rgb_out: list[np.ndarray | None] = [None] * len(depths_m)
    flow_out: list[np.ndarray | None] = [None] * len(depths_m)
    for indices in group_by_flow_shape(flows_mm):
        rgb, flow = _render_indices(
            taxim,
            depths_m,
            flows_mm,
            indices,
            pre_deformed=pre_deformed,
            return_deformed=return_deformed,
            allow_reference_rgb=allow_reference_rgb,
        )
        _store_group(rgb_out, flow_out, indices, rgb, flow)
    return (
        cast(tuple[np.ndarray, ...], tuple(rgb_out)),
        cast(tuple[np.ndarray, ...], tuple(flow_out)),
    )


def _render_indices(
    taxim: Any | None,
    depths_m: Sequence[np.ndarray],
    flows_mm: Sequence[np.ndarray],
    indices: tuple[int, ...],
    *,
    pre_deformed: bool,
    return_deformed: bool,
    allow_reference_rgb: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    depth_mm = np.stack(
        [np.asarray(depths_m[i], dtype=np.float32) * 1000.0
         for i in indices],
    )
    flow_batch = np.stack([flows_mm[i] for i in indices])
    return _render_group(
        taxim,
        depth_mm,
        flow_batch,
        pre_deformed=pre_deformed,
        return_deformed=return_deformed,
        allow_reference_rgb=allow_reference_rgb,
    )


def _store_group(
    rgb_out: list[np.ndarray | None],
    flow_out: list[np.ndarray | None],
    indices: tuple[int, ...],
    rgb: np.ndarray,
    flow: np.ndarray,
) -> None:
    for offset, index in enumerate(indices):
        rgb_out[index] = np.asarray(rgb[offset], dtype=np.uint8)
        flow_out[index] = np.asarray(flow[offset], dtype=np.float32)


def _render_group(
    taxim: Any | None,
    depth_mm: np.ndarray,
    flow_batch: np.ndarray,
    *,
    pre_deformed: bool,
    return_deformed: bool,
    allow_reference_rgb: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    if taxim is None:
        return _uncalibrated_rgb(depth_mm, flow_batch, allow_reference_rgb)
    expected = tuple(getattr(taxim, "default_marker_grid", ()))
    explicit = (
        flow_batch
        if tuple(flow_batch.shape[1:3]) == expected
        else None
    )
    rgb, _, flow = taxim.render_batch(
        depth_mm,
        draw_markers=True,
        pre_deformed=pre_deformed,
        explicit_marker_flow_mm=explicit,
        return_deformed=return_deformed,
    )
    return _checked_render_result(rgb, flow, depth_mm, flow_batch)


def _uncalibrated_rgb(
    depth_mm: np.ndarray,
    flow_batch: np.ndarray,
    allow_reference_rgb: bool,
) -> tuple[np.ndarray, np.ndarray]:
    if not allow_reference_rgb:
        from sensetwin.sensors.tactile.taxim_optical import (
            TaximCalibrationError,
        )

        raise TaximCalibrationError(
            "Taxim optical rendering requires a calibrated model; "
            "pseudo-RGB is available only with allow_reference_rgb=True"
        )
    return reference_rgb(depth_mm), flow_batch


def _checked_render_result(
    rgb: np.ndarray,
    flow: np.ndarray,
    depth_mm: np.ndarray,
    flow_batch: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    rgb_array = np.asarray(rgb)
    flow_array = np.asarray(flow)
    expected_rgb = (len(depth_mm), *depth_mm.shape[1:], 3)
    if rgb_array.shape != expected_rgb:
        raise ValueError(
            "Taxim RGB batch shape does not match depth input: "
            f"{rgb_array.shape} != {expected_rgb}"
        )
    if flow_array.shape != flow_batch.shape:
        raise ValueError(
            "Taxim marker-flow batch shape does not match input: "
            f"{flow_array.shape} != {flow_batch.shape}"
        )
    return rgb_array, flow_array


def reference_rgb(depth_mm: np.ndarray) -> np.ndarray:
    """Return non-hardware pseudo-RGB for explicit reference/test use only."""
    gy, gx = np.gradient(depth_mm, axis=(1, 2))
    nx = -gx * 1.4
    ny = -gy * 1.4
    nz = np.ones_like(depth_mm)
    inv = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz + 1e-6)
    nx, ny, nz = nx * inv, ny * inv, nz * inv
    channels = (
        np.clip(
            0.50 + 0.55 * (0.85 * nx + 0.20 * ny + 0.45 * nz)
            - 0.10 * depth_mm,
            0.0,
            1.0,
        ),
        np.clip(
            0.49 + 0.55 * (-0.42 * nx + 0.78 * ny + 0.45 * nz)
            - 0.08 * depth_mm,
            0.0,
            1.0,
        ),
        np.clip(
            0.55 + 0.55 * (-0.42 * nx - 0.78 * ny + 0.45 * nz)
            - 0.06 * depth_mm,
            0.0,
            1.0,
        ),
    )
    return np.clip(
        np.stack(channels, axis=-1) * 255.0,
        0,
        255,
    ).astype(np.uint8)
