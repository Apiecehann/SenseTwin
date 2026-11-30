"""The lens: every projection mode's own formula, the field of view, the distortion, and what a renderer may draw.

A lens is arithmetic, so its tests are arithmetic: each mode is asserted against the closed form the module docstring
states, each projection is asserted to survive its own inverse, and each field of view is asserted to be the focal
length it implies. Nothing here needs a simulator, a GPU or a scene — which is the point of putting the projection in
one place: the picture a camera produces is the composition of a mount (``tests/hardware/test_camera_tier.py``) and this.

The rest of the lens is tested beside this file: ``test_lens_distortion.py`` holds the distortion model and its
inverse, ``test_lens_model.py`` the lens as a value — its axes, resolution, centre, depth order, domain, report and
refusals — and ``test_lens_covering.py`` the covering pinhole a renderer is given when a prim cannot carry the lens.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from hardware.sensors.lens import (
    ANGULAR_MODES,
    DISTORTION_MODELS,
    IMAGE_PLANE_MODES,
    MODE_CYLINDRICAL,
    MODE_FISHEYE_EQUIDISTANT,
    MODE_FISHEYE_EQUISOLID,
    MODE_FISHEYE_ORTHOGRAPHIC,
    MODE_FISHEYE_STEREOGRAPHIC,
    MODE_ORTHOGRAPHIC,
    MODE_PANORAMIC,
    MODE_PERSPECTIVE,
    PROJECTION_MODES,
    RADIAL_MODES,
    LensModel,
)

from _lens_scene import HEIGHT, WIDTH, _direction, _lens


def _from_lon_lat(longitude_deg: float, latitude_deg: float) -> np.ndarray:
    """Returns the unit direction at a longitude and a latitude [deg]."""
    longitude, latitude = math.radians(longitude_deg), math.radians(latitude_deg)
    return np.array(
        [
            math.sin(longitude) * math.cos(latitude),
            math.sin(latitude),
            math.cos(longitude) * math.cos(latitude),
        ]
    )


def _radius_from_centre(lens: LensModel, direction: np.ndarray) -> float:
    """Returns how far a projected direction lands from the lens' optical centre [px]."""
    pixels, _, _ = lens.project(direction[None, :])
    centre = np.array(lens.centre)
    return float(np.linalg.norm(pixels[0] - centre))


def test_the_modes_partition_into_what_projects_a_direction_and_what_does_not():
    """Three groups, and the grouping is what the rest of the module's refusals are written on.

    ``RADIAL_MODES`` are the five whose image coordinate is a radius, ``ANGULAR_MODES`` adds the two that put an angle
    on each axis, and ``IMAGE_PLANE_MODES`` is the radial five again — which is where a distortion model is defined. The
    one mode in none of the angular groups is the orthographic lens, and that is the claim worth pinning: it is the
    only projection here that is not a map from a view direction, so it is the only one with no field of view at all.
    """
    assert PROJECTION_MODES == (
        "perspective",
        "fisheye_equidistant",
        "fisheye_equisolid",
        "fisheye_stereographic",
        "fisheye_orthographic",
        "panoramic",
        "cylindrical",
        "orthographic",
    )
    assert RADIAL_MODES == PROJECTION_MODES[:5]
    assert IMAGE_PLANE_MODES == RADIAL_MODES
    assert ANGULAR_MODES == PROJECTION_MODES[:7]
    assert MODE_ORTHOGRAPHIC not in ANGULAR_MODES
    assert set(PROJECTION_MODES) == set(RADIAL_MODES) | {MODE_PANORAMIC, MODE_CYLINDRICAL, MODE_ORTHOGRAPHIC}
    assert DISTORTION_MODELS == ("brown_conrady", "kannala_brandt", "radtan")


@pytest.mark.parametrize(
    ("mode", "mapping"),
    [
        (MODE_PERSPECTIVE, lambda theta: math.tan(theta)),
        (MODE_FISHEYE_EQUIDISTANT, lambda theta: theta),
        (MODE_FISHEYE_EQUISOLID, lambda theta: 2.0 * math.sin(theta / 2.0)),
        (MODE_FISHEYE_STEREOGRAPHIC, lambda theta: 2.0 * math.tan(theta / 2.0)),
        (MODE_FISHEYE_ORTHOGRAPHIC, lambda theta: math.sin(theta)),
    ],
)
def test_a_radial_mode_puts_a_ray_at_its_own_function_of_the_angle(mode: str, mapping) -> None:
    """The five formulas, each at a set of angles and each on four sides of the axis.

    The focal length is 800 px on an 800-px sensor so the pixel radius *is* ``800 * m(theta)`` and the assertion is the
    formula rather than a number that happens to come out of it. The four position angles matter: a mode that mapped the
    angle correctly and the direction wrongly would pass a single-axis check.
    """
    lens = LensModel(mode, 1.0, 1.0, 800, 800)
    assert lens.focal_px == pytest.approx(800.0)
    for theta_deg in (0.0, 5.0, 22.5, 45.0, 70.0):
        expected = 800.0 * mapping(math.radians(theta_deg))
        for psi_deg in (0.0, 37.0, 90.0, 180.0, 250.0):
            assert _radius_from_centre(lens, _direction(theta_deg, psi_deg)) == pytest.approx(expected, abs=1e-9)


def test_the_perspective_mode_is_the_pinhole_the_tier_has_always_had():
    """The one mode every run has ever rendered, checked where the tier's own numbers are.

    ``1.6 mm`` over ``2.4 mm`` at 480 px is a 320-px focal length and 73.7398 degrees across — the wrist camera's
    optics, which ``tests/hardware/test_camera_tier.py`` also pins from the mount's side. The 45-degree radius is the
    focal length itself, which is what ``r = f tan(theta)`` says at a quarter turn of the half-angle.
    """
    lens = _lens()
    assert lens.focal_px == pytest.approx(320.0)
    assert lens.horizontal_fov_deg == pytest.approx(73.7398, abs=1e-4)
    assert _radius_from_centre(lens, _direction(45.0)) == pytest.approx(320.0)


@pytest.mark.parametrize("mode", ANGULAR_MODES)
def test_every_angular_mode_survives_its_own_inverse(mode: str) -> None:
    """Project a direction and unproject the pixel, for each of the seven modes that see a direction.

    ``unproject`` is what turns a recorded frame back into rays — which is what a reprojection does
    (``visualization.reproject``) — so an error here is a picture that is subtly the wrong projection rather than a
    failure anyone would see. The bound is machine precision on a unit direction, and it is that tight because every
    mode's inverse is either closed-form or a bisection to ``1e-15`` rad.
    """
    lens = LensModel.from_fov(mode, 120.0, width=WIDTH, height=HEIGHT)
    for theta_deg in (0.0, 1.0, 15.0, 30.0, 45.0, 55.0):
        for psi_deg in (0.0, 37.0, 90.0, 180.0, 250.0):
            direction = _direction(theta_deg, psi_deg)
            pixels, _, inside = lens.project(direction[None, :])
            assert bool(inside[0]), f"{theta_deg} degrees is inside a 120-degree lens"
            _, back, back_inside = lens.unproject(pixels)
            assert bool(back_inside[0])
            assert np.linalg.norm(back[0] - direction) < 1e-12


@pytest.mark.parametrize(
    ("mode", "vertical"),
    [(MODE_PANORAMIC, lambda latitude: latitude), (MODE_CYLINDRICAL, lambda latitude: math.tan(latitude))],
)
def test_the_two_axis_modes_put_the_two_angles_on_the_two_axes(mode: str, vertical) -> None:
    """The equirectangular and cylindrical maps, against their closed forms at four points.

    The horizontal axis is the longitude divided by the focal length in both, which is what makes a full turn exactly
    ``2 pi f`` pixels wide; they differ only in what the vertical axis does — the latitude itself for the
    equirectangular projection, its tangent for the cylindrical one, which is what keeps a level panorama's vertical
    lines straight.
    """
    lens = LensModel.from_fov(mode, 120.0, width=WIDTH, height=HEIGHT)
    assert lens.focal_px == pytest.approx((WIDTH / 2.0) / math.radians(60.0))
    for longitude_deg, latitude_deg in ((0.0, 0.0), (30.0, 20.0), (-45.0, -30.0), (60.0, 45.0)):
        pixels, depth, inside = lens.project(_from_lon_lat(longitude_deg, latitude_deg)[None, :])
        assert bool(inside[0])
        # The depth of a wide mode is the distance from the eye, not the forward distance: on a unit direction that is 1.
        assert depth[0] == pytest.approx(1.0)
        assert pixels[0][0] == pytest.approx(
            WIDTH / 2.0 + lens.focal_px * math.radians(longitude_deg), abs=1e-9
        )
        assert pixels[0][1] == pytest.approx(
            HEIGHT / 2.0 - lens.focal_px * vertical(math.radians(latitude_deg)), abs=1e-9
        )


def test_the_orthographic_mode_maps_metres_onto_pixels_with_parallel_rays():
    """The one mode that is not a map from a direction, and the three things that follow from it.

    Its scale is pixels per metre, so a point's image coordinate does not depend on how far away it is; its rays are
    parallel, so they have an origin and not just a direction; and it has no field of view, because an angle is a
    statement about a ray and every ray it has points the same way. Its depth is the forward distance, which is the only
    order two points on one of its rays can be painted in.
    """
    lens = LensModel(MODE_ORTHOGRAPHIC, 1.0, 1.0, WIDTH, HEIGHT)
    assert lens.focal_px == pytest.approx(480.0)
    assert lens.orthographic_extent_m == pytest.approx((1.0, 270.0 / 480.0))

    points = np.array([[0.0, 0.0, 5.0], [0.1, -0.05, 1.0], [-0.2, 0.15, 0.5]])
    pixels, depth, inside = lens.project(points)
    assert inside.all()
    assert pixels == pytest.approx(np.array([[240.0, 135.0], [288.0, 159.0], [144.0, 63.0]]))
    assert depth == pytest.approx([5.0, 1.0, 0.5])
    assert lens.sorts_by_distance is False

    origins, directions, ray_inside = lens.unproject(pixels)
    assert ray_inside.all()
    # The rays are parallel and their origins are where each pixel's lateral offset is; a `direction` alone would lose
    # which pixel a ray came from, which is the whole difference between this mode and the other seven.
    assert directions == pytest.approx(np.tile([0.0, 0.0, 1.0], (3, 1)))
    assert origins == pytest.approx(np.array([[0.0, 0.0, 0.0], [0.1, -0.05, 0.0], [-0.2, 0.15, 0.0]]))

    for axis in ("horizontal", "vertical", "diagonal"):
        with pytest.raises(ValueError, match="no field of view"):
            lens.fov_deg(axis)
    with pytest.raises(ValueError, match="no field of view to solve for"):
        LensModel.from_fov(MODE_ORTHOGRAPHIC, 60.0, width=WIDTH, height=HEIGHT)


@pytest.mark.parametrize("mode", ANGULAR_MODES)
@pytest.mark.parametrize("wanted", [30.0, 73.7398, 120.0, 170.0])
def test_a_field_of_view_is_the_focal_length_that_gives_it(mode: str, wanted: float) -> None:
    """``from_fov`` and ``fov_deg`` are one quantity read in two directions, and they have to agree exactly.

    A lens is quoted by its field of view far more often than by its focal length, and a lens that stated both would be
    two knobs for one number. The constructor solves for the focal length instead, so the round trip below is an
    identity and not an approximation; a thousandth of a degree of slack is there only for the bisection's tolerance,
    which is ``1e-15`` rad.
    """
    lens = LensModel.from_fov(mode, wanted, width=WIDTH, height=HEIGHT)
    assert lens.horizontal_fov_deg == pytest.approx(wanted, abs=1e-6)
    # Only the ratio of the two lens numbers is ever read, and it is the one the field of view asked for.
    assert lens.focal_px == pytest.approx(WIDTH * lens.focal_length / lens.horizontal_aperture)


@pytest.mark.parametrize(
    ("mode", "wanted"),
    [
        (MODE_PERSPECTIVE, 180.0),
        (MODE_PERSPECTIVE, 200.0),
        (MODE_FISHEYE_ORTHOGRAPHIC, 200.0),
        (MODE_FISHEYE_STEREOGRAPHIC, 360.0),
        (MODE_FISHEYE_EQUIDISTANT, 400.0),
        (MODE_PANORAMIC, 400.0),
    ],
)
def test_a_field_of_view_wider_than_a_mode_can_represent_is_refused(mode: str, wanted: float) -> None:
    """Where a mode's map stops being a projection, and the refusal names why.

    A pinhole's radius is a ``tan``, so it covers every radius before a half turn and has no 180-degree lens to build; a
    stereographic fisheye approaches a full turn as an asymptote; an orthographic fisheye's radius *shrinks* again past a
    quarter turn, so a wider field would fold the picture onto itself. A lens that quietly produced a focal length for
    one of these would be a lens whose field of view is not the number it was asked for.
    """
    with pytest.raises(ValueError, match="field of view|cannot have|stops at|spans a full turn|approaches a full turn"):
        LensModel.from_fov(mode, wanted, width=WIDTH, height=HEIGHT)


@pytest.mark.parametrize(
    ("mode", "domain"),
    [
        (MODE_PERSPECTIVE, 90.0),
        (MODE_FISHEYE_EQUIDISTANT, 180.0),
        (MODE_FISHEYE_EQUISOLID, 180.0),
        (MODE_FISHEYE_STEREOGRAPHIC, 180.0),
        (MODE_FISHEYE_ORTHOGRAPHIC, 90.0),
    ],
)
def test_a_radial_mode_has_no_pixel_past_its_domain(mode: str, domain: float) -> None:
    """The domain, and what "outside" means: not off the picture, but *no picture*.

    Two of the five modes stop at a quarter turn: a pinhole divides by a distance, so nothing at or behind its image
    plane has a pixel, and an orthographic fisheye's radius is ``sin(theta)``, which folds back on itself past 90
    degrees. The other three reach a half turn, and a half turn is the **whole sphere** — every direction has an angle
    of at most 180 degrees from the axis, the remainder being the azimuth that runs around it — so there is no ray
    outside them at all, which is asserted rather than left implied.

    The out-of-domain case comes back with a pixel in the array and ``inside`` false, which is the flag a renderer culls
    on, and it is a flag and not an exception because the case arrives constantly: every triangle that straddles the
    edge of a fisheye's circle has a vertex on each side.
    """
    lens = LensModel(mode, 1.0, 1.0, WIDTH, HEIGHT)
    assert lens.domain_deg == pytest.approx(domain)
    assert bool(lens.project(_direction(domain - 1.0)[None, :])[2][0])
    if domain < 180.0:
        assert not bool(lens.project(_direction(domain + 1.0)[None, :])[2][0])
    else:
        assert bool(lens.project(_direction(179.9)[None, :])[2][0])
        # A ray 0.1 degrees off the back is far out on the rim, not near the centre: every one of the three maps sends a
        # half turn past the focal length, and this is the assertion that the back of the sphere is not the middle of
        # the picture.
        assert _radius_from_centre(lens, _direction(179.9)) > 0.9 * lens.focal_px
    behind = lens.project(np.array([[0.0, 0.0, -1.0]]))
    assert not bool(behind[2][0]), (
        "the direction exactly opposite the axis has no pixel in any radial mode: the azimuth — hence *where* on the "
        "rim — is undefined there, which is the branch point of the map"
    )
    if domain >= 180.0:
        off_axis = np.array([[1e-3, 0.0, -1.0]])
        assert bool(lens.project(off_axis)[2][0]), "a ray a hair off the back axis is inside, and lands on the rim"


def test_an_angular_limit_narrows_the_domain_and_is_what_a_wide_fisheye_says():
    """A lens is not its mode's domain: a 200-degree fisheye is a half-turn map that is characterised over 200 degrees.

    The mode's own domain is where its arithmetic stops being injective; the limit is where the *lens* was measured. A
    ray between the two has a pixel and no meaning, and both ``project`` and ``unproject`` report it the same way, which
    is what keeps a reprojection from painting an uncharacterised angle as if it were known.
    """
    lens = LensModel.from_fov(MODE_FISHEYE_EQUIDISTANT, 200.0, width=WIDTH, height=HEIGHT, angular_limit_deg=100.0)
    assert lens.domain_deg == pytest.approx(100.0)
    assert bool(lens.project(_direction(99.0)[None, :])[2][0])
    assert not bool(lens.project(_direction(101.0)[None, :])[2][0])

    pixels, _, _ = lens.project(_direction(101.0)[None, :])
    assert not bool(lens.unproject(pixels)[2][0]), "the pixel of a ray past the limit is not inside the lens either"

    unlimited = LensModel.from_fov(MODE_FISHEYE_EQUIDISTANT, 200.0, width=WIDTH, height=HEIGHT)
    assert unlimited.domain_deg == pytest.approx(180.0), "the mode's own domain is a half turn"


def test_a_pixel_beyond_a_fisheye_circle_has_no_ray():
    """The other direction of the same rule, measured on the *pixel* side.

    A fisheye's radius is bounded — an orthographic one's stops at ``f``, an equidistant one's at ``pi/2 f`` — so the
    corners of a sensor wider than the circle are pixels the lens never filled. ``unproject`` marks them rather than
    returning the edge angle as if it were the pixel's ray.
    """
    lens = LensModel(MODE_FISHEYE_ORTHOGRAPHIC, 1.0, 1.0, 480, 480)
    centre = np.array(lens.centre)
    inside = np.array([centre + [0.0, 0.0], centre + [lens.focal_px - 1.0, 0.0], centre + [lens.focal_px + 1.0, 0.0]])
    _, directions, mask = lens.unproject(inside)
    assert mask.tolist() == [True, True, False]
    assert directions[0] == pytest.approx([0.0, 0.0, 1.0])
    # A pixel at radius `r` is a ray at `sin(theta) = r/f`, which is this mode's own map read backwards.
    assert directions[1][0] == pytest.approx((lens.focal_px - 1.0) / lens.focal_px)
    assert directions[1][2] == pytest.approx(math.cos(math.asin((lens.focal_px - 1.0) / lens.focal_px)))
    assert directions[2][2] == pytest.approx(0.0, abs=1e-12), "the pixel outside the circle lands on the domain's edge"
