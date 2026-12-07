"""Read the camera products a recording explicitly requested."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from sensetwin.sensors.vision.camera import (
    _resolve_env_ids,
    frames_from_sensor,
    level_camera,
)
from sensetwin.sensors.vision.camera_optics import installed_lens

__all__ = ["camera_products_from_sensor"]


def _bilinear(
    image: np.ndarray,
    columns: np.ndarray,
    rows: np.ndarray,
) -> np.ndarray:
    """Sample a float image at one pair of fractional coordinates per pixel."""
    height, width = image.shape[:2]
    x = np.clip(columns, 0.0, float(width - 1))
    y = np.clip(rows, 0.0, float(height - 1))
    left = np.floor(x).astype(np.int64)
    top = np.floor(y).astype(np.int64)
    right = np.minimum(left + 1, width - 1)
    bottom = np.minimum(top + 1, height - 1)
    fx = (x - left)[..., None]
    fy = (y - top)[..., None]
    return (
        image[top, left] * (1.0 - fx) * (1.0 - fy)
        + image[top, right] * fx * (1.0 - fy)
        + image[bottom, left] * (1.0 - fx) * fy
        + image[bottom, right] * fx * fy
    )


def _hdr_plane(image: np.ndarray, lens: Any) -> np.ndarray:
    """Apply the camera's lens route to one HDR image."""
    if lens is None:
        return image
    if lens.resample is not None:
        return _resampled_hdr(image, lens.resample)
    return _masked_hdr(image, lens)


def _resampled_hdr(image: np.ndarray, plan: Any) -> np.ndarray:
    """Resample radiance and clear target pixels with no source ray."""
    result = _bilinear(image, plan.columns, plan.rows)
    result[~np.asarray(plan.seen, dtype=bool)] = 0.0
    return result


def _masked_hdr(image: np.ndarray, lens: Any) -> np.ndarray:
    """Clear pixels outside a renderer ray grid."""
    grid = lens.grid
    if grid is not None and grid.outside:
        image[~grid.inside] = 0.0
    return image


def _hdr_from_sensor(
    sensor: Any,
    env_ids: Sequence[int] | None,
) -> np.ndarray:
    """Copy one camera's float32 HDR batch and apply its lens."""
    level_camera(sensor)
    data = sensor.data
    output = getattr(data, "output", None) or {}
    buffer = output.get("rgb_hdr")
    if buffer is None:
        prim = getattr(getattr(sensor, "cfg", None), "prim_path", "camera")
        raise RuntimeError(
            f"camera {prim} was asked to record rgb_hdr but has no such "
            f"buffer; its outputs are {sorted(output)}"
        )
    device = buffer.torch[..., :3].detach().cpu().numpy()
    selected = _resolve_env_ids(env_ids, int(device.shape[0]))
    values = np.asarray(device[selected], dtype=np.float32)
    lens = installed_lens(sensor)
    return np.stack(
        [_hdr_plane(image, lens) for image in values],
        axis=0,
    ).astype(np.float32, copy=False)


def camera_products_from_sensor(
    sensor: Any,
    data_types: Sequence[str],
    *,
    env_ids: Sequence[int] | None = None,
) -> dict[str, np.ndarray]:
    """Return host camera products keyed by their schema names."""
    requested = tuple(str(name) for name in data_types)
    rgb, depth = frames_from_sensor(sensor, env_ids=env_ids)
    products = {"rgb": rgb}
    if depth is not None and "depth" in requested:
        products["depth"] = depth
    if "rgb_hdr" in requested:
        products["rgb_hdr"] = _hdr_from_sensor(sensor, env_ids)
    return products
