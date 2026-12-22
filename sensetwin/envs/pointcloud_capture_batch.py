"""Host boundary helpers for batched point-cloud capture outputs."""
from __future__ import annotations

from sensetwin.sensors.geometry.fps_batch import farthest_point_sample_batch
from sensetwin.sensors.geometry.geometry_3d import FusedPointCloud


def as_fused_clouds(items, bounds: tuple) -> list[FusedPointCloud]:
    """Attach workspace bounds to ordered public cloud payloads."""
    return [
        FusedPointCloud(
            xyz=item.xyz, rgb=item.rgb, source_ids=item.source_ids,
            source_names=item.source_names, bounds=bounds,
        )
        for item in items
    ]


def sample_captured_clouds(
    clouds: list[FusedPointCloud], num_points: int | None, backend: str,
) -> tuple[FusedPointCloud, ...]:
    """Sample already-host clouds, used only by pre-fused capture input."""
    if num_points is None:
        return tuple(clouds)
    count = int(num_points)
    if count < 1:
        raise ValueError("num_points must be positive or None")
    nonempty = [
        index for index, cloud in enumerate(clouds) if cloud.num_points > 0
    ]
    sampled = farthest_point_sample_batch(
        [clouds[index].xyz for index in nonempty], count,
        seed=0, backend=backend,
    )
    selected = dict(zip(nonempty, sampled, strict=True))
    return tuple(
        _selected_cloud(cloud, selected.get(index))
        for index, cloud in enumerate(clouds)
    )


def _selected_cloud(cloud: FusedPointCloud, indices) -> FusedPointCloud:
    if indices is None:
        return cloud
    return FusedPointCloud(
        xyz=cloud.xyz[indices], rgb=cloud.rgb[indices],
        source_ids=cloud.source_ids[indices],
        source_names=cloud.source_names, bounds=cloud.bounds,
    )


def capture_point_arrays(
    clouds: tuple[FusedPointCloud, ...], num_points: int | None,
) -> tuple[object, ...]:
    """Convert final sampled clouds to model-ready float32 XYZRGB arrays."""
    if num_points is None:
        return tuple(None for _ in clouds)
    return tuple(_point_array(cloud, int(num_points)) for cloud in clouds)


def _point_array(cloud: FusedPointCloud, count: int) -> object:
    import numpy as np

    if cloud.num_points == 0:
        return np.zeros((count, 6), dtype=np.float32)
    return cloud.as_xyzrgb_float32()
