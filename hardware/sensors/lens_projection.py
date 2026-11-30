"""A lens' arithmetic: the mode's map from an angle to a radius, its inverse, and the field of view they imply.

``project`` and ``unproject`` are the two directions every renderer here goes through, and the field-of-view arithmetic
is the same map read at the frame's own edges. It is a mixin of :class:`~hardware.sensors.lens_model.LensModel` rather
than a module of functions because every answer is a statement about *this* lens — its mode, its distortion and its
domain.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from hardware.sensors.lens_modes import (
    MODE_CYLINDRICAL,
    MODE_FISHEYE_EQUIDISTANT,
    MODE_FISHEYE_EQUISOLID,
    MODE_FISHEYE_ORTHOGRAPHIC,
    MODE_FISHEYE_STEREOGRAPHIC,
    MODE_ORTHOGRAPHIC,
    MODE_PANORAMIC,
    MODE_PERSPECTIVE,
)


#: How far past a mode's own domain a point may sit and still be projected [-]. Only the bisection in `_angle_for`
#: needs it: a radius a hair outside the domain has no angle, and returning the domain's edge angle is the honest
#: answer for a caller that is drawing a surface whose triangle straddles the edge.
_ANGLE_TOLERANCE: float = 1e-9

#: How close an undistorted image-plane point has to reproduce its recorded one to be inside the lens [-]. The units
#: are the coefficients' own, i.e. image-plane radii, so this is a ten-thousandth of a pixel at a 500-pixel focal
#: length — far past what any renderer resolves, and far short of what a stalled inverse leaves behind.
_INVERSE_TOLERANCE: float = 1e-9


class _LensProjection:
    __slots__ = ()

    # ---- the field of view -------------------------------------------------------------------------------------

    def _radius_for_angle(self, theta: Any) -> np.ndarray:
        """Returns the mode's normalized radius ``m(theta)``, before any distortion [-].

        Args:
            theta: Angle from the optical axis [rad].

        Returns:
            The radius in units of the focal length [-].
        """
        angle = np.asarray(theta, float)
        if self.mode == MODE_PERSPECTIVE:
            return np.tan(angle)
        if self.mode == MODE_FISHEYE_EQUIDISTANT:
            return angle
        if self.mode == MODE_FISHEYE_EQUISOLID:
            return 2.0 * np.sin(0.5 * angle)
        if self.mode == MODE_FISHEYE_STEREOGRAPHIC:
            return 2.0 * np.tan(0.5 * angle)
        if self.mode == MODE_FISHEYE_ORTHOGRAPHIC:
            return np.sin(angle)
        raise ValueError(
            f"a {self.mode!r} lens has no radius from the centre: its two image coordinates are its two angles (see "
            f"`project`), so it has a field of view per axis and not one radius"
        )

    def _angle_for_radius(self, radius: Any) -> np.ndarray:
        """Returns the angle a normalized radius was mapped from — the inverse of :meth:`_radius_for_angle`.

        Bisection rather than a closed form, for one reason: with a Kannala-Brandt polynomial on top the map is no
        longer one of the five named functions, and bisecting a monotone map is exact to the tolerance and cannot
        diverge. Sixty passes resolves an angle to a part in ``1e-15``, which is a thousandth of a pixel at any focal
        length this tier uses.

        The search is bounded by :attr:`domain_deg` and not by a half turn, which is what makes a field of view read
        back as the lens' own limit: an orthographic fisheye whose sensor corners reach past a quarter turn has no
        angle there, and the answer is 90 degrees rather than the 180 the radius would name.

        Args:
            radius: Radius in units of the focal length [-].

        Returns:
            The angle [rad], clamped to the lens' domain where the radius is outside it.
        """
        target = np.asarray(radius, float)
        low = np.zeros_like(target)
        high = np.full_like(target, math.radians(self.domain_deg))
        for _ in range(60):
            middle = 0.5 * (low + high)
            too_small = self._radius_for_angle(middle) * self.distortion.radial_scale(middle) < target
            low = np.where(too_small, middle, low)
            high = np.where(too_small, high, middle)
        return 0.5 * (low + high)

    def domain_radius(self) -> float:
        """Returns the widest normalized radius this lens' map reaches over its own domain [-].

        Sampled rather than evaluated at the domain's edge, because with a Kannala-Brandt polynomial on top the widest
        radius is not necessarily the one at the edge: the polynomial is a measured curve and nothing in it promises to
        be monotone. A thousand and one samples over the domain resolve the maximum far past what a pixel needs, and it
        is computed once per call rather than once per pixel.

        Public because it is a statement about the lens and not about the projection: a sensor whose corner reaches
        past this radius has pixels the lens has no ray for, which is a question a renderer asks (see
        :func:`hardware.sensors.rays.limitation`) and the lens can answer.
        """
        angles = np.linspace(0.0, math.radians(self.domain_deg), 1001)
        radii = self._radius_for_angle(angles) * self.distortion.radial_scale(angles)
        return float(np.max(radii))

    def fov_deg(self, axis: str = "horizontal") -> float:
        """Returns the field of view along an axis [deg] — the angle between the two image edges on that axis.

        The three axes are the ones a lens is quoted by: ``"horizontal"`` is the image's width, ``"vertical"`` its
        height, and ``"diagonal"`` its corner-to-corner. For a radial mode each is the mode's own map inverse evaluated
        at half the extent, so a fisheye's *diagonal* is not the hypotenuse of its two fields of view — the projection
        is not linear and the two are different statements; for the two angular modes the horizontal one is the
        longitude the width spans.

        Args:
            axis: ``"horizontal"``, ``"vertical"`` or ``"diagonal"``.

        Returns:
            The field of view [deg].

        Raises:
            ValueError: If the axis is not one of the three, or the lens is orthographic and has a width in metres
                instead: see :attr:`orthographic_extent_m`.
        """
        half = {
            "horizontal": self.width / 2.0,
            "vertical": self.height / 2.0,
            "diagonal": 0.5 * math.hypot(self.width, self.height),
        }
        if axis not in half:
            raise ValueError(f"axis {axis!r} is not horizontal, vertical or diagonal")
        if self.mode == MODE_ORTHOGRAPHIC:
            raise ValueError(
                f"an orthographic lens has no field of view along any axis: it maps metres of the scene onto pixels, "
                f"and it covers {self.orthographic_extent_m[0]:.3f} x {self.orthographic_extent_m[1]:.3f} m at this "
                f"focal length. An angle is a statement about a ray, and its rays are all parallel"
            )
        radius = half[axis] / self.focal_px
        if self.mode in (MODE_PANORAMIC, MODE_CYLINDRICAL):
            # The two angles are the two axes: the width spans a longitude of `u/f` radians.
            return math.degrees(2.0 * radius)
        return math.degrees(2.0 * float(self._angle_for_radius(radius)))

    @property
    def horizontal_fov_deg(self) -> float:
        """The horizontal field of view [deg]; see :meth:`fov_deg`."""
        return self.fov_deg("horizontal")

    @property
    def vertical_fov_deg(self) -> float:
        """The vertical field of view [deg]; see :meth:`fov_deg`."""
        return self.fov_deg("vertical")

    @property
    def diagonal_fov_deg(self) -> float:
        """The diagonal field of view [deg]; see :meth:`fov_deg`."""
        return self.fov_deg("diagonal")

    # ---- projection --------------------------------------------------------------------------------------------

    def project(self, points: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Projects points to pixels.

        Args:
            points: ``(n, 3)`` points in the **optical frame** [m] — ``+x`` right, ``+y`` up, ``+z`` forward along the
                optical axis, which is the convention a USD camera's ``-Z`` view direction and ``+Y`` up become once
                the image is written with its rows downwards.

        Returns:
            ``(pixels, depth, inside)``:

            * ``pixels`` — ``(n, 2)`` ``(u, v)`` with ``v`` increasing *downwards*, which is the image's own order;
            * ``depth`` — ``(n,)`` how far along the view each point is [m], which is what a painter's sort orders by:
              the forward distance for the two modes that look along the axis, and the distance from the eye for the
              wide ones, where the forward distance is not monotone along a ray (see :attr:`sorts_by_distance`);
            * ``inside`` — ``(n,)`` whether the mode's own domain covers the direction. False is not "off the picture"
              (a point outside the image rectangle is off the picture), it is "this projection has no pixel for it":
              behind a pinhole, past the angle a fisheye is modelled for, or exactly on the optical axis *behind* the
              camera — the branch point every radial map has there, where the azimuth and so the position on the rim is
              undefined. A point outside the domain still has a pixel in the array, and that pixel means nothing.
        """
        p = np.atleast_2d(np.asarray(points, float))
        if p.ndim != 2 or p.shape[1] != 3:
            raise ValueError(f"points must be (n, 3) in the optical frame and are {p.shape}")
        x, y, z = p[:, 0], p[:, 1], p[:, 2]
        cx, cy = self.centre
        if self.mode == MODE_ORTHOGRAPHIC:
            pixels = np.stack([cx + self.focal_px * x, cy - self.focal_px * y], axis=1)
            inside = np.ones(len(p), dtype=bool)
            return pixels, z.copy(), inside

        norm = np.sqrt(x * x + y * y + z * z)
        rho = np.hypot(x, y)
        safe_norm = np.where(norm < 1e-12, 1.0, norm)
        safe_rho = np.where(rho < 1e-12, 1.0, rho)
        if self.mode in (MODE_PANORAMIC, MODE_CYLINDRICAL):
            longitude = np.arctan2(x, z)
            lateral = np.hypot(x, z)
            latitude = np.arctan2(y, np.where(lateral < 1e-12, 1e-12, lateral))
            if self.mode == MODE_PANORAMIC:
                # Equirectangular: the latitude proper, so equal steps of angle are equal steps of pixels on both axes.
                vertical = np.arcsin(np.clip(y / safe_norm, -1.0, 1.0))
            else:
                # Cylindrical: the same longitude with the vertical axis a `tan`, so a level panorama keeps its
                # vertical lines straight at the price of stretching what is above and below.
                vertical = np.tan(latitude)
            pixels = np.stack([cx + self.focal_px * longitude, cy - self.focal_px * vertical], axis=1)
            inside = np.arccos(np.clip(z / safe_norm, -1.0, 1.0)) <= math.radians(self.domain_deg)
            return pixels, norm.copy(), inside

        theta = np.arctan2(rho, z)
        radius = self._radius_for_angle(theta) * self.distortion.radial_scale(theta)
        # A ray exactly on the optical axis has no azimuth, and the two cases are not the same: in *front* the radius is
        # zero and the pixel is the image's centre, which is where every mode puts it, while *behind* the radius is the
        # mode's own maximum and the azimuth — hence which point of that rim — is undefined. That second case is the
        # branch point of every radial map, and it is reported outside rather than guessed at: a pixel picked by a
        # fallback would be a surface drawn from a discontinuity, which is what `visualization.software`'s span guard
        # exists to drop.
        on_axis = rho <= 1e-12
        unit_x = np.where(on_axis, 0.0, x / safe_rho)
        unit_y = np.where(on_axis, 0.0, y / safe_rho)
        xn, yn = self.distortion.apply_image_plane(radius * unit_x, radius * unit_y)
        pixels = np.stack([cx + self.focal_px * xn, cy - self.focal_px * yn], axis=1)
        inside = np.degrees(theta) <= self.domain_deg + math.degrees(_ANGLE_TOLERANCE)
        inside &= ~(on_axis & (z < 0.0))
        if self.mode == MODE_PERSPECTIVE:
            inside &= z > 0.0
        return pixels, np.where(self.sorts_by_distance, norm, z).copy(), inside

    def unproject(self, pixels: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Returns the ray through each pixel — the inverse of :meth:`project`.

        Args:
            pixels: ``(n, 2)`` ``(u, v)`` pixel coordinates, with ``v`` increasing downwards.

        Returns:
            ``(origins, directions, inside)``:

            * ``origins`` — ``(n, 3)`` where each ray starts [m]. Zero for every central projection; the lateral offset
              that makes the rays parallel for :data:`MODE_ORTHOGRAPHIC`, whose rays do not share an origin;
            * ``directions`` — ``(n, 3)`` unit ray directions in the optical frame [-];
            * ``inside`` — ``(n,)`` whether the pixel lies within the lens' modelled domain, i.e. within the radius or
              angle the projection inverts over *and* within reach of its distortion model's inverse. A pixel outside
              it still has a direction in the array, and that direction is the domain's edge rather than the pixel's
              ray.
        """
        uv = np.atleast_2d(np.asarray(pixels, float))
        if uv.ndim != 2 or uv.shape[1] != 2:
            raise ValueError(f"pixels must be (n, 2) and are {uv.shape}")
        cx, cy = self.centre
        xn = (uv[:, 0] - cx) / self.focal_px
        yn = (cy - uv[:, 1]) / self.focal_px
        if self.mode == MODE_ORTHOGRAPHIC:
            origins = np.stack([xn, yn, np.zeros(len(uv))], axis=1)
            directions = np.tile(np.array([0.0, 0.0, 1.0]), (len(uv), 1))
            return origins, directions, np.ones(len(uv), dtype=bool)

        if self.mode in (MODE_PANORAMIC, MODE_CYLINDRICAL):
            longitude = xn
            if self.mode == MODE_PANORAMIC:
                latitude = yn
            else:
                latitude = np.arctan(yn)
            cos_latitude = np.cos(latitude)
            directions = np.stack(
                [np.sin(longitude) * cos_latitude, np.sin(latitude), np.cos(longitude) * cos_latitude], axis=1
            )
            theta = np.arccos(np.clip(directions[:, 2], -1.0, 1.0))
            inside = theta <= math.radians(self.domain_deg) + _ANGLE_TOLERANCE
            return np.zeros((len(uv), 3)), directions / np.linalg.norm(directions, axis=1, keepdims=True), inside

        recorded_x, recorded_y = xn.copy(), yn.copy()
        xn, yn = self.distortion.remove_image_plane(xn, yn)
        radius = np.hypot(xn, yn)
        theta = self._angle_for_radius(radius)
        sin_theta = np.sin(theta)
        safe = np.where(radius < 1e-12, 1.0, radius)
        directions = np.stack(
            [
                np.where(radius > 1e-12, sin_theta * xn / safe, 0.0),
                np.where(radius > 1e-12, sin_theta * yn / safe, 0.0),
                np.cos(theta),
            ],
            axis=1,
        )
        inside = radius <= self.domain_radius() + _ANGLE_TOLERANCE
        # The undistortion is an iterative solve, so "this pixel has an ideal point" is a measurement and not a
        # property: a pixel whose inverse did not reproduce it is not inside the lens, whatever angle it landed on.
        inside &= self.distortion.residual(xn, yn, recorded_x, recorded_y) <= _INVERSE_TOLERANCE
        return np.zeros((len(uv), 3)), directions, inside
