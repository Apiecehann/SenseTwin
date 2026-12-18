"""Per-environment RealSense depth post-processing for camera snapshots."""

from __future__ import annotations

import zlib

import numpy as np

from sensetwin.sensors.vision.lens import LensModel


def profiled_depth(
    depth: np.ndarray,
    fresh: np.ndarray,
    frames: np.ndarray,
    rgb: np.ndarray,
    lens: LensModel,
    profile: str,
    view_name: str,
) -> np.ndarray:
    if profile in ("", "clean", "gt", "ideal", "none"):
        return depth
    from sensetwin.sensors.vision.realsense_depth import (
        apply_realsense_depth_model,
        resolve_depth_profile,
    )

    resolved = resolve_depth_profile(profile, view_name=view_name)
    if not resolved:
        return depth
    return _apply_depth_profile(
        depth, fresh, frames, rgb, lens, resolved, view_name,
    )


def _apply_depth_profile(
    depth: np.ndarray,
    fresh: np.ndarray,
    frames: np.ndarray,
    rgb: np.ndarray,
    lens: LensModel,
    resolved: str,
    view_name: str,
) -> np.ndarray:
    from sensetwin.sensors.vision.realsense_depth import (
        apply_realsense_depth_model,
    )

    view_crc = zlib.crc32(str(view_name).encode("utf-8")) & 0xFFFFFFFF
    depth_mod = depth.copy()
    for e_idx in np.flatnonzero(fresh):
        seed_e = (
            (int(frames[e_idx]) * 1000003)
            ^ (int(e_idx) * 9176)
            ^ view_crc
        ) & 0xFFFFFFFF
        depth_mod[e_idx] = apply_realsense_depth_model(
            depth[e_idx], lens, profile=resolved, rgb=rgb[e_idx], seed=seed_e,
        )
    return depth_mod
