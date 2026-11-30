"""The covering pinhole a renderer can be given, and the pixel map between it and the lens a run asked for.

A USD camera prim carries a centred ideal pinhole and nothing else, so a wide, distorted or off-centre lens is drawn
through a pinhole that contains it and resampled (`hardware/sensors/lens_cover.py`). This is the route's own
arithmetic: what the covering pinhole is, what it costs, which lenses need one, and where it refuses.
"""

from __future__ import annotations

import pytest

from hardware.sensors.lens import (
    MODE_CYLINDRICAL,
    MODE_FISHEYE_EQUIDISTANT,
    MODE_FISHEYE_ORTHOGRAPHIC,
    MODE_ORTHOGRAPHIC,
    MODE_PANORAMIC,
    MODE_PERSPECTIVE,
    Distortion,
    LensModel,
    cover_magnification,
    covering_pinhole,
    needs_resample,
    pixel_centres,
    pixel_map,
)

from _lens_scene import HEIGHT, WIDTH, _lens


# --------------------------------------------------------- a lens a renderer can only be given, and the map between two


def _equidistant(fov_deg: float) -> LensModel:
    """Returns an equidistant fisheye of a horizontal field of view, on the tier's own grid."""
    return LensModel.from_fov(MODE_FISHEYE_EQUIDISTANT, fov_deg, width=WIDTH, height=HEIGHT)


def test_the_covering_pinhole_of_a_centred_ideal_pinhole_is_that_pinhole():
    """The case that makes the route free: the shipped mounts are drawn through the prim they already have.

    A pinhole's own corner angle is what :func:`covering_pinhole` covers, so the focal length solves back to the lens'
    own and the prim's two numbers do not move. An ``ovrtx`` run that names no lens is therefore bit-identical to what
    it was before this route existed, which is what ``tests/integration/test_renderer_backends.py`` measures on a frame.
    """
    for mount_lens in (_lens(), LensModel.from_fov(MODE_PERSPECTIVE, 58.11, width=WIDTH, height=HEIGHT)):
        cover = covering_pinhole(mount_lens)
        assert cover.mode == MODE_PERSPECTIVE and cover.is_ideal and cover.principal_point is None
        assert cover.focal_px == pytest.approx(mount_lens.focal_px, rel=1e-12)
        assert not needs_resample(mount_lens), "and no lens is resampled for one the prim states exactly"


def test_the_covering_pinhole_contains_every_pixel_of_a_fisheye_it_is_made_for():
    """The property the route rests on, measured on the grid rather than argued: no target pixel is uncovered.

    The pinhole is built from the frame's steepest slopes, so it touches the frame on whichever axis binds first and
    contains the rest. The instrument is the map itself: every pixel of the mount's lens has a sample, so a frame
    resampled through it has no black rim it did not ask for. 120 degrees across is a lens the tier's own ``--fov`` flag
    can state and is well inside the cap — measured, the frame's steepest slopes are **2.232966** and **1.254004** where
    the covering pinhole bounds them at **2.251816** and **1.266647**.
    """
    target = _equidistant(120.0)
    cover = covering_pinhole(target)
    assert cover.focal_px < target.focal_px, "a covering pinhole of a wide lens is a shorter lens, not a longer one"
    columns, rows, seen = pixel_map(cover, target)
    assert columns.shape == (HEIGHT * WIDTH,) and rows.shape == columns.shape
    assert seen.all(), f"{int((~seen).sum())} of {seen.size} fisheye pixels have no pinhole pixel"
    # And the sample is where the projection says: the frame's axial pixel lands within a pixel of the pinhole's own
    # centre — the optical axis is at (240, 135), which is the corner where four pixel centres meet and not one of them
    # — and a pixel off the axis lands exactly where its own direction projects to in the covering pinhole.
    centre = (HEIGHT // 2) * WIDTH + WIDTH // 2
    assert abs(columns[centre] - (cover.width / 2 - 0.5)) < 1.0
    assert abs(rows[centre] - (cover.height / 2 - 0.5)) < 1.0
    for index in (0, WIDTH - 1, HEIGHT * WIDTH - 1):
        _, directions, _ = target.unproject(pixel_centres(target)[index][None, :])
        expected, _, _ = cover.project(directions)
        assert (columns[index], rows[index]) == pytest.approx(
            (float(expected[0, 0]) - 0.5, float(expected[0, 1]) - 0.5), abs=1e-9
        ), "the map is one projection composed with another's inverse, and not a second implementation of either"


def test_a_lens_too_wide_for_a_covering_pinhole_is_refused_with_both_angles():
    """Where the route stops, and why it is a number rather than a preference.

    A pinhole spends its pixels by ``tan`` and a wide lens spends them by the angle, so the covering pinhole is
    enormously finer at its rim than at its centre — ``sec^2`` of its half angle, **14.93** at the cap — and that
    resolution is spent on the mount's rim. The cap is what makes the tier's own ``--fov 180`` example a refusal: at
    this 16:9 grid a 180-degree equidistant fisheye reaches **103.26** deg at its corners, and 75 is the cap. The
    widest this grid admits is **130.7** degrees across, whose corner is 74.98.
    """
    wide = _equidistant(180.0)
    assert wide.covering_half_angle_deg() == pytest.approx(103.26, abs=0.01)
    with pytest.raises(ValueError, match="103.26 deg from the optical axis") as refused:
        covering_pinhole(wide)
    assert "206.52-degree pinhole" in str(refused.value) and "150 degrees" in str(refused.value)
    # The cap admits a real fisheye and refuses the next one up, so it is a boundary and not a formality.
    assert covering_pinhole(_equidistant(130.7)).focal_px == pytest.approx(73.89, abs=0.01)
    with pytest.raises(ValueError, match="77.45 deg from the optical axis"):
        covering_pinhole(_equidistant(135.0))


def test_the_magnification_a_covering_pinhole_costs_is_a_stated_number():
    """The whole of what the route costs, as an area: a pinhole's pixels per radian rise, a wide lens' do not.

    Measured against the tier's own grid, so the cost of the lens a run asks for is a number and not a surprise: 1.000
    for a lens the prim states (covered by itself), **4.624** at 120 degrees across, **8.110** at the widest the cap
    admits, and 1.586 for a pinhole whose principal point is 60 px off the grid's middle — because an offset makes the
    frame reach further on one axis, and the covering pinhole has to be short enough for the steeper one.
    """
    assert cover_magnification(_lens()) == pytest.approx(1.0, rel=1e-12), "a pinhole is covered by itself"
    assert cover_magnification(_equidistant(120.0)) == pytest.approx(4.624, abs=0.001)
    assert cover_magnification(_equidistant(130.7)) == pytest.approx(8.110, abs=0.01)
    assert cover_magnification(_lens(principal_point=(300.0, 100.0))) == pytest.approx(1.586, abs=0.001)
    # A narrow fisheye is the other direction and it is real: the prim rendered the axis finer than the mount asks for,
    # so the resample averages neighbours there rather than interpolating them.
    assert cover_magnification(_equidistant(60.0)) == pytest.approx(1.301, abs=0.001)


@pytest.mark.parametrize(
    "lens, expected",
    [
        (MODE_PERSPECTIVE, False),
        (MODE_FISHEYE_EQUIDISTANT, True),
        (MODE_PANORAMIC, True),
        (MODE_CYLINDRICAL, True),
    ],
)
def test_which_lenses_a_prim_has_to_be_told_about(lens: str, expected: bool) -> None:
    """Three of the ways a lens differs from what a USD camera prim can carry, and the one that is not a difference."""
    resolved = _lens(lens) if lens == MODE_PERSPECTIVE else LensModel.from_fov(lens, 90.0, width=WIDTH, height=HEIGHT)
    assert needs_resample(resolved) is expected


def test_a_distorted_or_off_centre_pinhole_also_needs_the_route():
    """The pinhole that is not *ideal*, which is the half of this that has nothing to do with fisheyes.

    A calibration's radial coefficients and a principal point off the grid's middle are both statements the camera prim
    here cannot carry, so both are lenses a prim-reading backend would silently draw as something else. Neither is
    reachable as a wide lens' trick: a pinhole with ``k1 = -0.28`` needs a covering lens of **241.31** px where its own
    is 320, and one whose centre is 60 px off the middle needs **254.12**.
    """
    distorted = _lens(distortion=Distortion(radial=(-0.28, 0.07, 0.0)))
    assert needs_resample(distorted)
    cover = covering_pinhole(distorted)
    assert cover.is_ideal and cover.focal_px == pytest.approx(241.308, abs=0.01)
    assert pixel_map(cover, distorted)[2].all()
    off_centre = _lens(principal_point=(300.0, 100.0))
    assert needs_resample(off_centre)
    cover = covering_pinhole(off_centre)
    assert cover.principal_point is None, "the prim is a centred pinhole; the offset is what the resample puts back"
    assert cover.focal_px == pytest.approx(254.118, abs=0.01)
    assert cover.focal_px < off_centre.focal_px, "an offset frame reaches further on one axis, so the cover is shorter"
    assert pixel_map(cover, off_centre)[2].all(), "including the far corner the offset pushes away from the centre"


def test_an_orthographic_lens_has_no_angle_to_cover():
    """Parallel rays are not directions, so there is no pinhole that contains them and the refusal says so."""
    orthographic = LensModel.from_focal_px(80.0, width=WIDTH, height=HEIGHT, mode=MODE_ORTHOGRAPHIC)
    with pytest.raises(ValueError, match="no angle to cover"):
        orthographic.covering_half_angle_deg()
    with pytest.raises(ValueError, match="no angle to cover"):
        covering_pinhole(orthographic)


def test_a_lens_the_map_cannot_move_between_is_refused_by_name():
    """The orthographic refusal is the mapping's own, and it names which side of the pair is the problem."""
    pinhole = _lens()
    orthographic = LensModel.from_focal_px(80.0, width=WIDTH, height=HEIGHT, mode=MODE_ORTHOGRAPHIC)
    with pytest.raises(ValueError, match="source lens is an orthographic"):
        pixel_map(orthographic, pinhole)
    with pytest.raises(ValueError, match="target lens is an orthographic"):
        pixel_map(pinhole, orthographic)


def test_the_covering_half_angle_is_the_field_of_view_half_of_a_frame_inside_its_domain():
    """The two statements are not the same and are the same here: a lens whose whole frame has rays reaches its corner.

    The difference between them is the black rim: a lens whose sensor samples past its own projection has pixels with no
    ray, and no pinhole is asked to cover a direction the lens itself does not have.
    """
    narrow = LensModel.from_fov(MODE_PERSPECTIVE, 90.0, width=WIDTH, height=HEIGHT)
    assert narrow.covering_half_angle_deg() == pytest.approx(narrow.diagonal_fov_deg / 2.0, rel=1e-9)
    # A focal length so short that the corners pass a quarter turn: the frame's own diagonal is wider than the domain,
    # and the covering angle stops at the domain rather than following the rectangle.
    past = LensModel.from_focal_px(100.0, width=WIDTH, height=HEIGHT, mode=MODE_FISHEYE_ORTHOGRAPHIC)
    assert past.diagonal_fov_deg / 2.0 == pytest.approx(90.0, abs=1e-9)
    assert past.covering_half_angle_deg() == pytest.approx(90.0, abs=1e-9)
