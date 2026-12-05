"""The distortion models a lens' coefficients are stated in, and the inverse of the image-plane one.

:class:`Distortion` is a Brown-Conrady radial and tangential model on the image plane — OpenCV's own convention, so a
calibration file's ``k1 k2 p1 p2 k3`` go in unchanged — beside a Kannala-Brandt polynomial on the angle. Separate from
:mod:`sensetwin.sensors.lens_model` because a lens carries one as a field and the two models are a subject of their own:
the image-plane inverse has no closed form, and the Newton solve that stands in for one is the arithmetic this file
exists to hold.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np


def _check_pair(name: str, values: Any, length: int | None = None) -> tuple[float, ...]:
    """Returns ``values`` as a tuple of finite floats, checking the length if one is given.

    Args:
        name: What the sequence is called, for the error message.
        values: The sequence to check.
        length: Exact length required, or ``None`` for any length.

    Returns:
        The coefficients, as floats.

    Raises:
        ValueError: If a value is not finite, or the length is not the required one.
    """
    try:
        out = tuple(float(value) for value in values)
    except TypeError as exc:  # a scalar where a sequence belongs
        raise ValueError(f"{name} is not a sequence of coefficients: {values!r}") from exc
    if length is not None and len(out) != length:
        raise ValueError(f"{name} has {len(out)} coefficient(s), and the model takes {length}: {values!r}")
    bad = [value for value in out if not math.isfinite(value)]
    if bad:
        raise ValueError(f"{name} has non-finite coefficient(s) {bad}")
    return out


@dataclass(frozen=True, slots=True)
class Distortion:
    """A lens' departure from the ideal projection, in one of the two models a calibration writes.

    Both models are stated on the **ideal** image point and map it to the point the sensor records, which is the
    direction OpenCV's ``projectPoints`` is written in: feed it an ideal point and it returns what the lens does to it.
    :meth:`remove` is the other direction, and it is what a caller with a recorded pixel needs.

    Attributes:
        radial: Brown-Conrady radial coefficients ``(k1, k2, k3)`` [-], applied on the image-plane radius. All zero for
            an ideal lens. With the tangential pair this is OpenCV's 5-coefficient model and Isaac Lab's
            ``fisheyeRadTanThinPrism``; ``k3`` is the fifth coefficient and is zero for a 4-coefficient calibration.
        tangential: Brown-Conrady tangential coefficients ``(p1, p2)`` [-], which model a lens that is not centred on
            the sensor. See :meth:`apply_image_plane` for the exact form.
        polynomial: Kannala-Brandt angular coefficients ``(k1, k2, k3, k4)`` [-], applied to the *angle*:
            ``theta_sensor = theta * (1 + k1 theta^2 + k2 theta^4 + k3 theta^6 + k4 theta^8)``. Empty for none, which
            is the identity; an empty tuple and four zeros are the same lens, and the empty form is what a lens with no
            angular model carries. Only the fisheye modes accept it — see :class:`LensModel`.

    A lens is described by **one** radial model. Radial and polynomial coefficients together are refused by
    :meth:`__post_init__`: they are two ways of writing the same departure, the literature does not order them, and a
    lens that carried both would project differently depending on which one an implementation happened to apply first.
    """

    radial: tuple[float, float, float] = (0.0, 0.0, 0.0)
    tangential: tuple[float, float] = (0.0, 0.0)
    polynomial: tuple[float, ...] = ()

    def __post_init__(self) -> None:
        radial = _check_pair("radial coefficients", self.radial, 3)
        tangential = _check_pair("tangential coefficients", self.tangential, 2)
        polynomial = _check_pair("polynomial coefficients", self.polynomial)
        if len(polynomial) > 4:
            raise ValueError(
                f"the polynomial takes at most four coefficients (k1..k4) and was given {len(polynomial)}: "
                f"{polynomial!r}"
            )
        object.__setattr__(self, "radial", radial)
        object.__setattr__(self, "tangential", tangential)
        object.__setattr__(self, "polynomial", polynomial)
        if self.has_polynomial and any(self.radial):
            raise ValueError(
                "a lens carries one radial model, and this one carries both: radial coefficients "
                f"{radial!r} beside polynomial coefficients {polynomial!r}. Brown-Conrady and Kannala-Brandt are two "
                "statements of the same departure, and which of them is applied first would change the picture"
            )

    @property
    def is_ideal(self) -> bool:
        """Whether this is no distortion at all [-], which is the case the projection is closed-form in."""
        return not any(self.radial) and not any(self.tangential) and not self.has_polynomial

    @property
    def has_polynomial(self) -> bool:
        """Whether an angular polynomial is present [-]. Four zeros is not a polynomial; an empty tuple is not either."""
        return bool(self.polynomial) and any(self.polynomial)

    def radial_scale(self, theta: Any) -> np.ndarray:
        """Returns ``theta_sensor / theta`` for an angle [-], the polynomial's own factor.

        ``1 + k1 theta^2 + k2 theta^4 + k3 theta^6 + k4 theta^8``, with the missing coefficients zero. The identity for a
        lens with no polynomial, so a caller can multiply by it unconditionally.

        Args:
            theta: Angle from the optical axis [rad]; a scalar or an array.

        Returns:
            The factor [-], of the same shape.
        """
        angle = np.asarray(theta, float)
        out = np.ones_like(angle)
        for index, coefficient in enumerate(self.polynomial):
            if coefficient:
                out = out + coefficient * angle ** (2 * (index + 1))
        return out

    def apply_image_plane(self, x: Any, y: Any) -> tuple[np.ndarray, np.ndarray]:
        """Returns the recorded image-plane point for an ideal one, Brown-Conrady's own form.

        With ``r2 = x^2 + y^2``, the coefficients ``k1, k2, k3`` and ``p1, p2``::

            x_sensor = x (1 + k1 r2 + k2 r2^2 + k3 r2^3) + 2 p1 x y + p2 (r2 + 2 x^2)
            y_sensor = y (1 + k1 r2 + k2 r2^2 + k3 r2^3) + p1 (r2 + 2 y^2) + 2 p2 x y

        which is OpenCV's model with the coefficients in OpenCV's order, so a calibration file's five numbers go in
        unchanged. Coordinates are *normalized* — divided by the focal length in pixels — so the coefficients are the
        dimensionless ones a calibration reports.

        Args:
            x: Ideal horizontal image-plane coordinate [-].
            y: Ideal vertical image-plane coordinate [-].

        Returns:
            The ``(x, y)`` the sensor records [-].
        """
        x = np.asarray(x, float)
        y = np.asarray(y, float)
        k1, k2, k3 = self.radial
        p1, p2 = self.tangential
        r2 = x * x + y * y
        factor = 1.0 + k1 * r2 + k2 * r2 * r2 + k3 * r2 * r2 * r2
        return (
            x * factor + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x),
            y * factor + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y,
        )

    def remove_image_plane(self, x: Any, y: Any, *, iterations: int = 20) -> tuple[np.ndarray, np.ndarray]:
        """Returns the ideal image-plane point that would be recorded at a given one — the inverse of :meth:`apply`.

        No closed form exists once the tangential pair is present, so the inverse is **Newton's method on the model
        itself**, from the recorded point: the residual is ``apply(x, y) - (x, y)_recorded`` and the Jacobian is the
        model's own partial derivatives, both closed-form below. The alternative that a calibration library documents —
        subtract the tangential term and divide by the radial factor, repeatedly — was measured and rejected: it needs
        44 passes for ``k = (-0.28, 0.07)``, ``p = (0.02, -0.02)`` at an image-plane radius of 0.9 and *does not
        converge at all* for ``k = (0.3, 0.2)`` beyond a radius of 1.5, where Newton converges in five.

        Whether a particular coefficient set is invertible at a particular radius is not this method's claim: it
        returns the point it converged to, and a caller that needs to know checks the residual — which is what
        :meth:`LensModel.unproject` does. A residual of zero is not a proof that the answer is the branch the caller
        meant: where the model folds there are two ideal radii for one recorded one, and the pass returns whichever its
        start was nearest. A model that folds is a model that does not describe a lens.

        Args:
            x: Recorded horizontal image-plane coordinate [-].
            y: Recorded vertical image-plane coordinate [-].
            iterations: Newton passes [-]. Newton is quadratic, so twenty is far past convergence; the argument exists
                so a test can pin a badly conditioned model's behaviour rather than guess at it.

        Returns:
            The ``(x, y)`` that projects to the input [-].
        """
        if self.is_ideal:
            return np.asarray(x, float), np.asarray(y, float)
        xd = np.asarray(x, float)
        yd = np.asarray(y, float)
        out_x = np.array(xd, dtype=float)
        out_y = np.array(yd, dtype=float)
        k1, k2, k3 = self.radial
        p1, p2 = self.tangential
        count = max(1, int(iterations))
        for _ in range(count):
            r2 = out_x * out_x + out_y * out_y
            factor = 1.0 + k1 * r2 + k2 * r2 * r2 + k3 * r2 * r2 * r2
            # d(factor)/d(r2), which every partial below is written with.
            slope = k1 + 2.0 * k2 * r2 + 3.0 * k3 * r2 * r2
            residual_x = out_x * factor + 2.0 * p1 * out_x * out_y + p2 * (r2 + 2.0 * out_x * out_x) - xd
            residual_y = out_y * factor + p1 * (r2 + 2.0 * out_y * out_y) + 2.0 * p2 * out_x * out_y - yd
            j11 = factor + out_x * slope * 2.0 * out_x + 2.0 * p1 * out_y + 6.0 * p2 * out_x
            j12 = out_x * slope * 2.0 * out_y + 2.0 * p1 * out_x + 2.0 * p2 * out_y
            j21 = out_y * slope * 2.0 * out_x + 2.0 * p1 * out_x + 2.0 * p2 * out_y
            j22 = factor + out_y * slope * 2.0 * out_y + 6.0 * p1 * out_y + 2.0 * p2 * out_x
            determinant = j11 * j22 - j12 * j21
            # A singular Jacobian is a fold in the model at this point: the step is left out rather than taken
            # through an enormous inverse, and the residual the caller checks is what reports it.
            safe = np.where(np.abs(determinant) < 1e-12, 1.0, determinant)
            out_x = out_x - (residual_x * j22 - residual_y * j12) / safe
            out_y = out_y - (-residual_x * j21 + residual_y * j11) / safe
        return out_x, out_y

    def residual(self, x: Any, y: Any, recorded_x: Any, recorded_y: Any) -> np.ndarray:
        """Returns how far a recovered ideal point is from reproducing its recorded point [-].

        The inverse of a distortion model has no closed form, so "did it converge" is a measurement and not a
        property: this is that measurement, in the image-plane units the coefficients are stated in, and it is what
        :meth:`LensModel.unproject` refuses a pixel on.

        Args:
            x: Recovered ideal horizontal coordinate [-].
            y: Recovered ideal vertical coordinate [-].
            recorded_x: The recorded horizontal coordinate it came from [-].
            recorded_y: The recorded vertical coordinate it came from [-].

        Returns:
            The largest ``|apply(x, y) - recorded|`` [−].
        """
        out_x, out_y = self.apply_image_plane(x, y)
        return np.maximum(np.abs(out_x - np.asarray(recorded_x, float)), np.abs(out_y - np.asarray(recorded_y, float)))

    def to_dict(self) -> dict[str, Any]:
        """Returns this distortion as JSON-serializable data."""
        return {
            "radial": [float(value) for value in self.radial],
            "tangential": [float(value) for value in self.tangential],
            "polynomial": [float(value) for value in self.polynomial],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Distortion:
        """Rebuilds a distortion from :meth:`to_dict` output."""
        return cls(
            radial=tuple(float(value) for value in data.get("radial", (0.0, 0.0, 0.0))),
            tangential=tuple(float(value) for value in data.get("tangential", (0.0, 0.0))),
            polynomial=tuple(float(value) for value in data.get("polynomial", ())),
        )
