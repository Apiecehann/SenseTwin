"""
**The distortion inverse is measured, not assumed.** Brown-Conrady has no closed-form inverse, and the iteration a
calibration library documents was measured to stall for the coefficients a wide-angle lens really carries; the shipped
inverse is Newton's method on the model, and the round trips below are pinned at the strong end of the range. The
measurement is why the assertion can be machine precision rather than "close enough".
"""

from __future__ import annotations

import numpy as np
import pytest

from hardware.sensors.lens import (
    MODE_FISHEYE_EQUIDISTANT,
    MODE_ORTHOGRAPHIC,
    MODE_PANORAMIC,
    MODE_PERSPECTIVE,
    Distortion,
    LensModel,
)

from _lens_scene import HEIGHT, WIDTH, _direction, _lens


def test_distortion_is_the_open_cv_model_with_the_coefficients_in_its_order():
    """Brown-Conrady, asserted from its own two terms rather than from a table of numbers.

    A purely radial model multiplies the radius by ``1 + k1 r^2 + k2 r^4 + k3 r^6``, which is the whole of the radial
    term; the tangential pair is what makes the model non-radial, and it is checked on a point of the y-axis, where its
    two terms are ``x = p2`` and ``y = y (1 + 3 p1)`` with no radial part to hide behind. Both are what OpenCV's own
    equations say at those points, so a coefficient read off a calibration file means the same thing here.
    """
    ideal = np.array([0.5, 0.0])
    radial = Distortion(radial=(0.1, -0.02, 0.01))
    x, y = radial.apply_image_plane(ideal[0], ideal[1])
    factor = 1.0 + 0.1 * 0.25 - 0.02 * 0.0625 + 0.01 * 0.015625
    assert (float(x), float(y)) == pytest.approx((0.5 * factor, 0.0))

    tangential = Distortion(tangential=(0.01, -0.02))
    x, y = tangential.apply_image_plane(0.0, 1.0)
    assert (float(x), float(y)) == pytest.approx((-0.02, 1.0 + 3.0 * 0.01))


def test_no_distortion_at_all_is_the_identity_and_the_mode_is_untouched():
    """The case every lens in this tier is in, and the one the ideal short-circuit exists for."""
    ideal = Distortion()
    assert ideal.is_ideal and not ideal.has_polynomial
    x, y = ideal.apply_image_plane(0.3, -0.7)
    assert (float(x), float(y)) == (0.3, -0.7)
    back_x, back_y = ideal.remove_image_plane(0.3, -0.7)
    assert (float(back_x), float(back_y)) == (0.3, -0.7)

    lens = _lens()
    assert lens.is_ideal
    straight, _, _ = lens.project(_direction(20.0, 30.0)[None, :])
    distorted = _lens(distortion=Distortion(radial=(0.2, -0.05, 0.0)))
    bent, _, _ = distorted.project(_direction(20.0, 30.0)[None, :])
    assert np.linalg.norm(bent[0] - np.array(lens.centre)) > np.linalg.norm(straight[0] - np.array(lens.centre))


@pytest.mark.parametrize(
    "distortion",
    [
        Distortion(radial=(0.1, -0.05, 0.01)),
        Distortion(radial=(-0.28, 0.07, 0.0), tangential=(0.001, -0.002)),
        Distortion(radial=(-0.28, 0.07, 0.0), tangential=(0.02, -0.02)),
        Distortion(radial=(0.3, 0.2, 0.0)),
        Distortion(radial=(1.0, 0.0, 0.0)),
        Distortion(polynomial=(0.02, -0.004, 0.001, 0.0)),
        Distortion(polynomial=(0.1, -0.02, 0.0, 0.0)),
    ],
    ids=["mild", "weak-tangential", "strong-tangential", "strong", "very-strong", "kb", "kb-strong"],
)
@pytest.mark.parametrize("radius", [0.2, 0.9, 1.5])
def test_the_distortion_inverse_reproduces_the_point_it_came_from(distortion: Distortion, radius: float) -> None:
    """The inverse at the strong end of the range a real lens carries, to machine precision.

    The range matters. The iteration a calibration library documents converges for a mild model and **stalls or
    diverges** for the two strong ones below — measured, ``k = (0.3, 0.2)`` leaves a 2.5 error at a radius of 1.5 and
    ``k = 1.0`` a 3.2 one — while Newton on the model converges to machine
    precision in under ten passes everywhere there is an inverse at all. The residual is asserted beside the error
    because it, and not the error, is what ``unproject`` can compute without knowing the answer.
    """
    ideal = np.array([[radius, 0.0], [0.0, radius], [radius * 0.6, radius * 0.8], [-radius * 0.7, radius * 0.2]])
    recorded_x, recorded_y = distortion.apply_image_plane(ideal[:, 0], ideal[:, 1])
    recovered_x, recovered_y = distortion.remove_image_plane(recorded_x, recorded_y)
    recovered = np.stack([recovered_x, recovered_y], axis=1)
    assert np.max(np.abs(recovered - ideal)) < 1e-9
    assert np.max(distortion.residual(recovered_x, recovered_y, recorded_x, recorded_y)) < 1e-9


def test_a_distorted_angular_lens_round_trips_a_ray_through_its_pixel():
    """The whole composition: ray, mode, distortion, pixel, distortion removed, mode inverted, ray.

    This is what a recorded frame's pixels mean under a calibration, and it is the assertion that the two halves of the
    module are wired in the order the docstring claims — the angular model scales the radius, the image-plane model
    bends the resulting point, and the inverse takes them off in the other order.
    """
    lens = LensModel.from_fov(
        MODE_FISHEYE_EQUIDISTANT,
        170.0,
        width=WIDTH,
        height=HEIGHT,
        distortion=Distortion(polynomial=(0.02, -0.004, 0.001, 0.0)),
    )
    for theta_deg in (0.0, 10.0, 45.0, 80.0):
        for psi_deg in (0.0, 60.0, 200.0):
            direction = _direction(theta_deg, psi_deg)
            pixels, _, inside = lens.project(direction[None, :])
            assert bool(inside[0])
            _, back, back_inside = lens.unproject(pixels)
            assert bool(back_inside[0])
            assert np.linalg.norm(back[0] - direction) < 1e-12


def test_a_radial_and_an_angular_model_together_are_refused():
    """One radial model per lens, and the refusal is what makes the projection order unambiguous.

    Brown-Conrady's radial term and the Kannala-Brandt polynomial are two statements of the same departure — a real
    calibration reports one or the other — and a lens carrying both would project differently depending on which an
    implementation happened to apply first. The front of a refusal names the coefficients it was given.
    """
    with pytest.raises(ValueError, match="one radial model"):
        Distortion(radial=(0.1, 0.0, 0.0), polynomial=(0.01,))
    with pytest.raises(ValueError, match="Kannala-Brandt"):
        _lens(MODE_PERSPECTIVE, distortion=Distortion(polynomial=(0.01,)))
    with pytest.raises(ValueError, match="defined on an image plane"):
        _lens(MODE_PANORAMIC, distortion=Distortion(radial=(0.1, 0.0, 0.0)))
    with pytest.raises(ValueError, match="defined on an image plane"):
        _lens(MODE_ORTHOGRAPHIC, distortion=Distortion(tangential=(0.01, 0.0)))
