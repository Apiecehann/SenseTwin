"""The lens as a value: its axes, its resolution, its centre, the depth it orders by, its report and its refusals.

The projection maps themselves are `tests/hardware/test_lens.py`; this is everything a ``LensModel`` says about
itself — its horizontal, vertical and diagonal fields of view, the picture it draws at another resolution, the
principal point a calibration shifts it by, the depth a wide mode orders by, the domain radius it reaches, the caption
it renders and the dictionary a recording writes it as — plus the fields it refuses to be given.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from hardware.sensors.lens import (
    ANGULAR_MODES,
    MODE_FISHEYE_EQUIDISTANT,
    MODE_FISHEYE_EQUISOLID,
    MODE_FISHEYE_ORTHOGRAPHIC,
    MODE_ORTHOGRAPHIC,
    Distortion,
    LensModel,
)

from _lens_scene import HEIGHT, WIDTH, _direction, _lens


def test_the_horizontal_and_vertical_fields_of_view_are_one_angle_and_not_a_ratio():
    """The three axes, on a lens whose numbers are easy to check by hand.

    A 320-px focal length on a 480x270 image is 73.74 degrees across and 45.48 degrees down, and the diagonal is
    neither the hypotenuse of the two nor twice anything: the projection is not linear in angle, so the diagonal field
    of view of a wide lens is *less* than the sum of its two. Both are reported for the same reason a lens is quoted
    both ways — a model consuming square images needs the vertical one.
    """
    lens = _lens()
    assert lens.horizontal_fov_deg == pytest.approx(73.739795, abs=1e-6)
    assert lens.vertical_fov_deg == pytest.approx(2.0 * math.degrees(math.atan(135.0 / 320.0)), abs=1e-9)
    assert lens.diagonal_fov_deg == pytest.approx(
        2.0 * math.degrees(math.atan(math.hypot(240.0, 135.0) / 320.0)), abs=1e-9
    )
    assert lens.horizontal_fov_deg < lens.diagonal_fov_deg < lens.horizontal_fov_deg + lens.vertical_fov_deg
    with pytest.raises(ValueError, match="not horizontal, vertical or diagonal"):
        lens.fov_deg("radial")


def test_a_wide_lens_reports_the_field_of_view_its_map_is_limited_to():
    """Where a radius has no angle, the answer is the lens' limit and not a number the radius would name.

    An orthographic fisheye's radius is ``sin(theta)``, so the sensor's *corners* — at a radius past the focal length —
    have no angle at all. Reporting the 180 degrees a naive inverse would reach for would be reporting a picture the
    lens cannot draw; the clamp is what makes the number usable.
    """
    wide = LensModel.from_fov(MODE_FISHEYE_ORTHOGRAPHIC, 170.0, width=WIDTH, height=HEIGHT)
    assert wide.horizontal_fov_deg == pytest.approx(170.0, abs=1e-6)
    assert wide.diagonal_fov_deg == pytest.approx(180.0, abs=1e-6), "the corners are past a quarter turn, so 180 is it"


@pytest.mark.parametrize("mode", ANGULAR_MODES)
def test_a_lens_at_another_resolution_is_the_same_picture_at_more_pixels(mode: str) -> None:
    """``at_resolution`` is how a panel is drawn at a video's own size, and the field of view must not move.

    The state renderer draws a mount's optics at whatever panel a recording is made at (``tools/render_video.py``), so
    the rescale is load-bearing: a lens that moved its field of view with its resolution would record a different scene
    at 960 px than the 480-px camera the task declared. Both are asserted — the field of view exactly, and the pixel
    coordinates in proportion, which is the same picture sampled twice.
    """
    small = LensModel.from_fov(mode, 100.0, width=WIDTH, height=HEIGHT, principal_point=(200.0, 120.0))
    large = small.at_resolution(WIDTH * 2, HEIGHT * 2)
    assert large.focal_px == pytest.approx(small.focal_px * 2.0)
    assert large.horizontal_fov_deg == pytest.approx(small.horizontal_fov_deg, abs=1e-9)
    assert large.vertical_fov_deg == pytest.approx(small.vertical_fov_deg, abs=1e-9)
    assert large.centre == pytest.approx((400.0, 240.0))

    direction = _direction(20.0, 33.0)
    small_pixels, _, _ = small.project(direction[None, :])
    large_pixels, _, _ = large.project(direction[None, :])
    assert large_pixels[0] == pytest.approx(2.0 * np.array(small_pixels[0]), abs=1e-9)


def test_a_principal_point_moves_the_image_and_cannot_be_off_the_sensor():
    """A centred lens is the default and a shifted one is a calibration, so the shift is honoured and bounded.

    The shift is what a calibration reports when the lens is not on the sensor's centre; a centre the sensor does not
    sample is a calibration for a different camera, and it is refused rather than clamped — an image whose distortion
    was removed about the wrong centre looks *nearly* right, which is the failure mode this whole module is written to
    avoid.
    """
    centred = _lens()
    shifted = _lens(principal_point=(200.0, 120.0))
    assert centred.centre == (WIDTH / 2.0, HEIGHT / 2.0)
    assert shifted.centre == (200.0, 120.0)
    direction = _direction(0.0)
    offset = np.array(shifted.project(direction[None, :])[0][0]) - np.array(centred.project(direction[None, :])[0][0])
    assert offset == pytest.approx((-40.0, -15.0))

    with pytest.raises(ValueError, match="outside the 480x270 image"):
        _lens(principal_point=(900.0, 100.0))
    with pytest.raises(ValueError, match="outside the 480x270 image"):
        _lens(principal_point=(100.0, -1.0))


def test_the_wide_modes_sort_by_distance_because_their_forward_distance_does_not():
    """Why ``depth`` is two different measurements, with the case that makes them differ.

    In a pinhole a point can only be in front, so its forward distance orders it; a fisheye sees behind itself, and a ray
    170 degrees off the axis is the *far* edge of its circle with a negative forward distance. Ordering a fisheye's
    triangles by the forward distance paints them inside out, so the depth a wide mode reports is the distance from the
    eye — which ``tools/render_video.py`` uses as its painter's key.
    """
    equidistant = LensModel.from_fov(MODE_FISHEYE_EQUIDISTANT, 200.0, width=WIDTH, height=HEIGHT)
    assert equidistant.sorts_by_distance is True
    assert _lens().sorts_by_distance is False
    assert LensModel(MODE_ORTHOGRAPHIC, 1.0, 1.0, WIDTH, HEIGHT).sorts_by_distance is False

    near, far = np.array([[0.0, 0.0, 1.0]]), _direction(170.0)[None, :] * 1.0
    pixels, depth, inside = equidistant.project(np.concatenate([near, far]))
    assert inside.all()
    assert depth[1] == pytest.approx(1.0), "the distance from the eye is 1 for both, and the forward distance is not"
    assert float(far[0][2]) < 0.0 < depth[1]
    assert depth[0] == pytest.approx(1.0) and pixels[1][0] != pytest.approx(pixels[0][0])


def test_the_domain_radius_is_a_statement_about_the_lens_and_not_about_a_renderer():
    """The widest radius the map reaches, which is what says whether a sensor's corners are inside the projection.

    A renderer is handed *rays*, so which projections can be drawn is not this module's question any more
    (``hardware.sensors.rays``). What is the lens' own is its domain: the mode's limit, the optional angular cap, and
    the widest radius the map reaches over that domain — sampled, because a Kannala-Brandt polynomial is a measured
    curve and nothing in it promises the widest radius is at the edge.
    """
    # A pinhole's domain ends at a quarter turn, where tan diverges: the sampled maximum is ~1.6e16, so no sensor
    # whose corners are at a finite radius can reach outside it. That is the mode with no unreachable pixels at all.
    assert _lens().domain_radius() > 1e15
    equidistant = _lens(mode=MODE_FISHEYE_EQUIDISTANT)
    assert equidistant.domain_radius() == pytest.approx(math.pi, rel=1e-6)
    assert _lens(mode=MODE_FISHEYE_EQUISOLID).domain_radius() == pytest.approx(2.0, rel=1e-6)
    assert _lens(mode=MODE_FISHEYE_ORTHOGRAPHIC).domain_radius() == pytest.approx(1.0, rel=1e-6)
    capped = _lens(mode=MODE_FISHEYE_EQUIDISTANT, angular_limit_deg=120.0)
    assert capped.domain_radius() == pytest.approx(math.radians(120.0), rel=1e-6)
    # A polynomial that pulls the map *in* at the far end is the case the sampling exists for: the widest radius is
    # somewhere in the interior, and well past what the domain's own edge reaches.
    polynomial = _lens(mode=MODE_FISHEYE_EQUIDISTANT, distortion=Distortion(polynomial=(0.03, -0.01)))
    edge = polynomial.project(_direction(180.0))[0][0]
    edge_radius = math.hypot(edge[0] - polynomial.centre[0], edge[1] - polynomial.centre[1]) / polynomial.focal_px
    assert polynomial.domain_radius() > 1.9 * edge_radius
    assert polynomial.domain_radius() < _lens(mode=MODE_FISHEYE_EQUIDISTANT).domain_radius()


def test_a_lens_describes_itself_in_the_terms_a_caption_needs():
    """What a panel says about the camera that drew it, ASCII, with the distortion named as a word and not a coefficient."""
    assert _lens().describe() == "perspective 480x270 f=320.0 px, fov 73.74 x 45.75 x 81.42 deg"
    assert _lens(mode=MODE_FISHEYE_EQUIDISTANT).describe().startswith("fisheye_equidistant 480x270")
    assert "distorted" in _lens(distortion=Distortion(radial=(0.2, 0.0, 0.0))).describe()
    orthographic = LensModel(MODE_ORTHOGRAPHIC, 1.0, 1.0, WIDTH, HEIGHT).describe()
    assert orthographic == "orthographic 480x270 at 480.0 px/m, covering 1.000 x 0.562 m"
    assert _lens().as_sequence() == (1.6, 2.4)


def test_a_lens_round_trips_through_its_own_dictionary():
    """A recording states the lens its frames were drawn with, so the form it is written in has to be exact.

    Every field is compared, including the ones a dict-based round trip usually drops: a principal point of ``None``
    against a shifted one, an empty polynomial against four zeros, and an angular limit of ``None`` against a number.
    """
    for lens in (
        _lens(),
        _lens(mode=MODE_FISHEYE_EQUISOLID, angular_limit_deg=100.0),
        _lens(principal_point=(200.0, 120.0), distortion=Distortion(radial=(-0.28, 0.07, 0.0), tangential=(0.001, -0.002))),
        _lens(mode=MODE_FISHEYE_EQUIDISTANT, distortion=Distortion(polynomial=(0.02, -0.004, 0.001, 0.0))),
        LensModel(MODE_ORTHOGRAPHIC, 1.0, 1.0, WIDTH, HEIGHT),
    ):
        assert LensModel.from_dict(lens.to_dict()) == lens
    assert LensModel.from_dict(_lens().to_dict()).to_dict() == _lens().to_dict()


@pytest.mark.parametrize(
    "kwargs",
    [
        {"mode": "catadioptric"},
        {"focal_length": 0.0},
        {"horizontal_aperture": -1.0},
        {"width": 0},
        {"height": -2},
        {"angular_limit_deg": 0.0},
        {"angular_limit_deg": 400.0},
        {"principal_point": (float("nan"), 10.0)},
    ],
)
def test_a_lens_that_is_not_one_is_refused(kwargs: dict) -> None:
    """The fields a lens cannot be wrong about, each refused where it is set rather than where it is used.

    A zero focal length is a division by zero in every projection; a resolution of zero is a pixel grid with no pixels;
    an angular limit outside a turn is not an angle; a NaN centre is a centre that compares false to itself and would
    silently make every ``inside`` mask false.
    """
    with pytest.raises(ValueError):
        _lens(**kwargs)


def test_projection_refuses_a_point_that_is_not_a_point():
    """Both directions of the projection check their input's shape, because a silent broadcast is a wrong picture."""
    lens = _lens()
    with pytest.raises(ValueError, match=r"\(n, 3\)"):
        lens.project(np.zeros((4, 2)))
    with pytest.raises(ValueError, match=r"\(n, 2\)"):
        lens.unproject(np.zeros((4, 3)))
