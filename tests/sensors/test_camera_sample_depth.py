"""Depth-only camera reads validate samples without reconstructing points."""

from __future__ import annotations

import numpy as np
import pytest

from sensetwin.sensors.geometry.pointcloud import depth_to_pointcloud
from sensetwin.sensors.vision.camera_sample import CameraSample
from sensetwin.sensors.vision.lens import LensModel


def _lens(mode: str = "perspective") -> LensModel:
    options = {"angular_limit_deg": 35.0} if mode != "perspective" else {}
    return LensModel(
        mode=mode,
        focal_length=24.0,
        horizontal_aperture=24.0,
        width=7,
        height=5,
        **options,
    )


def _sample(depth: np.ndarray, lens: LensModel) -> CameraSample:
    count = depth.shape[0]
    return CameraSample(
        rgb=np.zeros((count, lens.height, lens.width, 3), dtype=np.uint8),
        depth=depth,
        pose=np.zeros((count, 7), dtype=np.float32),
        timing=np.zeros((count, 4), dtype=np.float64),
        lens=lens,
    )


@pytest.mark.parametrize("mode", ["perspective", "fisheye_equidistant"])
def test_depth_mask_matches_unprojection_without_doing_it(
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
) -> None:
    lens = _lens(mode)
    depth = np.array(
        np.tile([0.0, -1.0, np.nan, np.inf, 0.25, 1.0, 2.0], (5, 1))[None],
        dtype=np.float64,
    )

    def forbidden(*args: object, **kwargs: object) -> None:
        raise AssertionError("depth-only read must not unproject")

    monkeypatch.setattr(
        "sensetwin.sensors.vision.camera_sample.depth_to_pointcloud",
        forbidden,
    )
    actual = _sample(depth, lens).values("depth")
    _, expected_mask = depth_to_pointcloud(depth, lens)
    expected = np.stack(
        (np.where(expected_mask, depth, 0), expected_mask),
        axis=-1,
    ).astype(np.float32)

    assert actual.dtype == np.float32
    assert np.array_equal(actual, expected)


def test_depth_selection_preserves_environment_order() -> None:
    lens = _lens()
    depth = np.ones((3, lens.height, lens.width), dtype=np.float32)
    depth[1] = 0
    depth[2] = np.nan

    actual = _sample(depth, lens).values("depth", env_ids=(2, 0))

    assert (actual[0, ..., 0] == 0).all()
    assert not actual[0, ..., 1].any()
    assert (actual[1, ..., 0] == 1).all()
    assert actual[1, ..., 1].all()


def test_pointcloud_product_still_reconstructs_geometry() -> None:
    lens = _lens()
    depth = np.ones((1, lens.height, lens.width), dtype=np.float32)

    actual = _sample(depth, lens).values("pointcloud")
    points, valid = depth_to_pointcloud(depth, lens)
    expected = np.concatenate(
        (np.where(valid[..., None], points, 0), valid[..., None]),
        axis=-1,
    ).astype(np.float32)

    assert np.array_equal(actual, expected)


def test_depth_shape_must_match_lens() -> None:
    lens = _lens()
    with pytest.raises(ValueError, match="disagrees with lens"):
        _sample(np.ones((1, 4, 7), dtype=np.float32), lens).values("depth")
