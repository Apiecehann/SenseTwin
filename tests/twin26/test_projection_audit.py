"""The independent check must use archived depth, pixel origin, pose and colour."""

import numpy as np
import pytest
from scripts.verify_twin26_projection import verify_pixels, depth_stats


def scene():
    rgb = np.zeros((2, 2, 2, 3), dtype=np.uint8)
    rgb[1, 1, 0] = [130, 0, 255]
    depth = np.zeros((2, 2, 2), dtype=np.uint16)
    depth[1, 1, 0] = 500
    k = np.repeat(np.eye(3)[None], 2, axis=0)
    k[1, 0, 0] = 2
    k[1, 0, 2] = 1
    t = np.repeat(np.eye(4)[None], 2, axis=0)
    t[1, :3, 3] = [1, 1, 1]
    return np.array([6]), np.array([[0.75, 0.5, 0.5, 130 / 255, 0, 1]], dtype="f"), rgb, depth, k, t


def test_multiview_pixel_origin_and_opengl_axes():
    args = scene()
    assert verify_pixels(*args) == 0
    args[2][1, 1, 0, 2] = 254
    with pytest.raises(ValueError, match="colour"):
        verify_pixels(*args)


@pytest.mark.parametrize("change", ["duplicate", "out_of_range", "depth", "pose", "intrinsics"])
def test_reject_mismatched_geometry(change):
    ids, cloud, rgb, depth, k, t = scene()
    if change == "duplicate":
        ids = np.repeat(ids, 2)
        cloud = np.repeat(cloud, 2, axis=0)
    elif change == "out_of_range":
        ids[0] = -1
    elif change == "depth":
        depth[1, 1, 0] = 0
    elif change == "pose":
        t[1, 1, 3] += 0.001
    else:
        k[1, 0, 0] = 3
    with pytest.raises(ValueError):
        verify_pixels(ids, cloud, rgb, depth, k, t)


def test_raster_audit_counts_persistent_and_transient_regions_separately():
    depth = np.full((35, 3, 4), 200, dtype="u2")
    depth[:, 1, 0] = 14
    depth[0, 0, 1] = 23
    depth[:, 0, 0] = 0
    depth[-1, 0, 1] = 0
    assert depth_stats(depth) == dict(
        min_valid_mm=14,
        under_30mm_pixels=36,
        frames_with_near=35,
        fixed_near_pixels=1,
        fixed_invalid_pixels=1,
        invalid_pixels=36,
        total_pixels=420,
    )
    depth[32] = 0
    with pytest.raises(ValueError, match="Empty depth frame"):
        depth_stats(depth)
