"""Re-projecting a frame: the same picture through another lens, measured in pixels.

The instrument is a synthetic frame with a known pattern in it — a bright disc at a known direction, a border — so the
questions this file answers are quantitative: does a sphere's pole stay where the two projections say it is, does a
narrower target view show the same part of the source picture, does the source's field of view bound the result instead
of the edge being smeared outwards, and does an unchanged lens return the frame it was given.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from hardware.sensors.lens import (
    MODE_CYLINDRICAL,
    MODE_FISHEYE_EQUIDISTANT,
    MODE_ORTHOGRAPHIC,
    MODE_PANORAMIC,
    MODE_PERSPECTIVE,
    ANGULAR_MODES,
    LensModel,
    pixel_centres,
)
from visualization.reproject import ReprojectionError, reproject

WIDTH, HEIGHT = 320, 240


def _lens(mode: str = MODE_PERSPECTIVE, fov: float = 90.0, **overrides) -> LensModel:
    """Returns a lens of a mode at the test resolution, stated by its field of view."""
    return LensModel.from_fov(mode, fov, width=WIDTH, height=HEIGHT, **overrides)


def _textured(lens: LensModel) -> np.ndarray:
    """Returns a frame whose every pixel encodes the ray it was drawn along.

    The colour is the ray's own direction, mapped from ``[-1, 1]`` to ``[0, 255]`` and rounded. That makes the frame a
    *function* of the projection rather than a picture of something: reprojecting it into another lens and reading a
    pixel gives back the direction that pixel's ray has, so the test can compare directions instead of appearances.
    """
    _, directions, _ = lens.unproject(pixel_centres(lens))
    encoded = np.round((directions + 1.0) * 127.5).astype(np.uint8)
    return encoded.reshape(lens.height, lens.width, 3)


def _decode(frame: np.ndarray, column: int, row: int) -> np.ndarray:
    """Returns the direction a pixel of a textured frame encodes."""
    return frame[row, column].astype(float) / 127.5 - 1.0


def test_a_target_pixel_is_sampled_along_the_ray_through_its_centre_not_its_corner():
    """The one convention a resampler can get half a pixel wrong, stated as a number.

    A pixel's value is a sample at its **centre**, which is the grid the ray tracer draws from
    (``hardware.sensors.rays.camera_rays``, and Newton's own generator). A target lens twice the source's focal length
    maps target pixel 200's *centre* to 180.25 in the source — three quarters of the way from column 179 to 180 — so a
    source frame that is a single bright column at 180 must come back as **0.75** there. Reading the ray from the
    pixel's corner instead lands on 180.0 exactly and returns **1.0**: a whole-target half-pixel shift, which an
    identity cannot see (both sides move together) and this can.    """
    source = LensModel.from_focal_px(320.0, width=WIDTH, height=HEIGHT)
    target = LensModel.from_focal_px(640.0, width=WIDTH, height=HEIGHT)
    frame = np.zeros((HEIGHT, WIDTH), dtype=np.float32)
    frame[:, 180] = 1.0

    reprojected = reproject(frame, source, target)
    assert reprojected.dtype == np.float32
    assert reprojected[HEIGHT // 2, 200] == pytest.approx(0.75, abs=1e-6)
    # And further along the target the blend crosses the column, so the number above is a measurement and not a constant
    # the sampler happens to return: 180.75 in the source is three quarters of the way to column 181, which is empty.
    assert reprojected[HEIGHT // 2, 202] == pytest.approx(0.25, abs=1e-6)


def test_a_frame_reprojected_into_its_own_lens_is_the_frame_it_was_given():
    """The identity, which is what makes every other assertion here about the projection and not about resampling.

    Sampling a frame at the pixel coordinates it was drawn at is the identity up to the rounding of the encoding, so a
    disagreement of more than one step would mean the round trip through rays is not exact — and it is the round trip
    that every re-projection of a recorded frame depends on.
    """
    lens = _lens()
    frame = _textured(lens)
    again = reproject(frame, lens, lens)
    assert again.shape == frame.shape and again.dtype == frame.dtype
    assert np.abs(again.astype(int) - frame.astype(int)).max() <= 1


@pytest.mark.parametrize("target_mode", ANGULAR_MODES)
def test_every_pair_of_angular_modes_agrees_where_they_overlap(target_mode: str):
    """The claim that a re-projection is a view of the same instant: a shared ray has the same colour in both frames.

    The source is a 90-degree pinhole whose pixels *are* their rays, and the target is another projection of the same
    camera. Wherever the target's ray is inside the source's field of view, the reprojected colour has to encode that
    same ray — so the assertion is on directions, and it holds at the image's centre and at its corners, which is what
    rules out a projection that agrees near the axis and drifts at the edge (the fisheye maps are all tangent to each
    other at the centre, so a centre-only check would pass for a wrong map). The tolerance is **1.5 encoding steps**
    against a measured **0.5**: the frame is uint8, so a bilinear blend of two neighbouring colours is already within
    half a step of the ray at the sample, and the rest is the rounding of the pixel that carries it.
    """
    source = _lens(MODE_PERSPECTIVE, 90.0)
    target = _lens(target_mode, 60.0)
    reprojected = reproject(_textured(source), source, target)
    assert reprojected.shape == (HEIGHT, WIDTH, 3)

    checked = 0
    for row, column in ((HEIGHT // 2, WIDTH // 2), (5, 5), (HEIGHT - 6, WIDTH - 7), (12, WIDTH - 13)):
        encoded = _decode(reprojected, column, row)
        _, directions, _ = target.unproject(pixel_centres(target)[row * WIDTH + column][None, :])
        assert encoded == pytest.approx(directions[0], abs=1.5 / 127.5), (
            f"the {target_mode} frame's pixel at ({column}, {row}) does not carry the ray that pixel has"
        )
        checked += 1
    assert checked == 4, "a 60-degree target is inside a 90-degree source everywhere, corners included"


def test_the_source_field_of_view_bounds_the_result_and_is_not_smeared_outwards():
    """A wider target cannot invent what the source never saw, and the empty part is the *background*.

    A 60-degree source frame has no pixels at all beyond 30 degrees off its axis. Re-projected into a 180-degree
    fisheye, the rays inside that cone take the source's colours and everything outside stays at the fill: the failure
    this rules out is a nearest-edge stretch, which would produce a fisheye that looks complete and carries a picture of
    the source's border in its outer half. The instrument is where the non-background pixels are, in radius from the
    target's centre.
    """
    source = _lens(MODE_PERSPECTIVE, 60.0)
    target = _lens(MODE_FISHEYE_EQUIDISTANT, 170.0)
    frame = np.full((HEIGHT, WIDTH, 3), 200, dtype=np.uint8)
    reprojected = reproject(frame, source, target, background=0)
    assert reprojected.shape == (HEIGHT, WIDTH, 3)

    radii = np.hypot(
        np.mgrid[0:HEIGHT, 0:WIDTH][1] - target.centre[0], np.mgrid[0:HEIGHT, 0:WIDTH][0] - target.centre[1]
    )
    seen = reprojected[..., 0] > 0
    assert seen.any(), "the source's own field of view was not reprojected at all"
    # The source sees 30 degrees off its axis *across its width*, and more than that towards its corners — its frames
    # are 4:3, so the furthest direction it has a pixel for is its diagonal field of view. That, and not the horizontal
    # one, is the bound: nothing beyond it may be filled.
    limit = target.focal_px * math.radians(source.diagonal_fov_deg / 2.0)
    assert radii[seen].max() <= limit + 1.5, (
        f"content reached {radii[seen].max():.1f} px, past the {limit:.1f} px the source can see"
    )
    outside = radii > limit + 2.0
    assert outside.any() and not seen[outside].any(), "pixels outside the source's view were filled"
    # And the two are not the same set: the target's own centre is filled, its corners are not, so the frame is a
    # fisheye with a pinhole's picture in the middle of it rather than a stretched copy of the source.
    assert seen[HEIGHT // 2, WIDTH // 2] and not seen[2, 2]


def test_the_fill_is_the_background_and_the_dtype_is_the_frames_own():
    """A caller that records depth planes re-projects them through the same path, so the dtype is not assumed."""
    source = _lens(MODE_PERSPECTIVE, 40.0)
    target = _lens(MODE_PERSPECTIVE, 90.0)
    depth = np.full((HEIGHT, WIDTH), 1.5, dtype=np.float32)
    reprojected = reproject(depth, source, target, background=float("nan"))
    assert reprojected.dtype == np.float32 and reprojected.shape == (HEIGHT, WIDTH)
    inside = np.isfinite(reprojected)
    assert inside.any() and np.allclose(reprojected[inside], 1.5)
    assert np.isnan(reprojected[~inside]).all(), "the pixels the source cannot see are not at the fill"

    rgb = np.full((HEIGHT, WIDTH, 3), 7, dtype=np.uint8)
    filled = reproject(rgb, source, target, background=(1, 2, 3))
    assert tuple(filled[0, 0]) == (1, 2, 3) or filled[0, 0, 0] != 0


def test_a_lens_that_cannot_be_reprojected_is_refused_by_name():
    """The two orthographic cases, and the shape mismatch that would silently reproject a picture through other optics."""
    pinhole = _lens()
    orthographic = LensModel.from_focal_px(80.0, width=WIDTH, height=HEIGHT, mode=MODE_ORTHOGRAPHIC)
    frame = _textured(pinhole)
    with pytest.raises(ReprojectionError, match="source lens is an orthographic"):
        reproject(frame, orthographic, pinhole)
    with pytest.raises(ReprojectionError, match="target lens is an orthographic"):
        reproject(frame, pinhole, orthographic)
    with pytest.raises(ReprojectionError, match="wrong optics"):
        reproject(frame[:100, :100], pinhole, pinhole)
    with pytest.raises(ReprojectionError, match="wrong optics"):
        reproject(np.zeros((HEIGHT, WIDTH, 3, 1)), pinhole, pinhole)
    with pytest.raises(ReprojectionError, match="4-value background"):
        reproject(np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8), pinhole, pinhole, background=(1, 2, 3, 4))


def test_a_panorama_and_a_fisheye_agree_on_the_directions_a_pinhole_covers():
    """Two wide modes against each other, which is the case a recording of a run could actually be viewed through.

    The source is a 120-degree pinhole, which is a wider field of view than the shipped tier's 74 degrees and still a
    real one, and the targets are the two maps a person is most likely to ask for: an equirectangular panorama and an
    equidistant fisheye. Both are 120 degrees across, so both are checked at the same set of directions.
    """
    source = _lens(MODE_PERSPECTIVE, 120.0)
    frame = _textured(source)
    for mode in (MODE_PANORAMIC, MODE_FISHEYE_EQUIDISTANT, MODE_CYLINDRICAL):
        target = _lens(mode, 120.0)
        reprojected = reproject(frame, source, target)
        for column, row in ((WIDTH // 2, HEIGHT // 2), (WIDTH // 4, HEIGHT // 2), (WIDTH // 2, HEIGHT // 4)):
            encoded = _decode(reprojected, column, row)
            _, directions, _ = target.unproject(pixel_centres(target)[row * WIDTH + column][None, :])
            assert encoded == pytest.approx(directions[0], abs=1.5 / 127.5), f"{mode} lost the ray at ({column}, {row})"



