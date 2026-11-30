"""The lens itself: its fields, the values it cannot be wrong about, and the frame they describe.

:class:`LensModel` is a camera's optics and the pixel grid they are sampled on, and this file is the class — its
fields, its refusals, the numbers it is read by, the frame's corners, and the same lens at another resolution. Its
arithmetic is the mixins beside it: :mod:`hardware.sensors.lens_projection` for the projection and the field of view,
:mod:`hardware.sensors.lens_constructors` for the ways a lens is made, and
:mod:`hardware.sensors.lens_serialization` for the ways it is written down.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from hardware.sensors.lens_constructors import _LensConstructors
from hardware.sensors.lens_distortion import Distortion
from hardware.sensors.lens_modes import (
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
)
from hardware.sensors.lens_projection import _LensProjection
from hardware.sensors.lens_serialization import _LensSerialization


@dataclass(frozen=True, slots=True)
class LensModel(_LensProjection, _LensConstructors, _LensSerialization):
    """A camera's optics and the pixel grid they are sampled on.

    The optics are the **projection mode** and the **focal length over the sensor width**, exactly as a USD camera
    carries them, and the grid is the resolution the lens is sampled at plus where its centre is. That pairing is not an
    accident of this dataclass: a focal length in metres means nothing until it is a ratio to a sensor
    (:meth:`focal_px`), and the ratio means nothing until it is applied to an image's width, so the four numbers are one
    object and a lens that has been moved to another resolution is a *new* lens (:meth:`at_resolution`).

    Attributes:
        mode: The projection, one of :data:`PROJECTION_MODES`.
        focal_length: Focal length [m], as a USD camera prim states it.
        horizontal_aperture: Sensor width [m], which is what turns :attr:`focal_length` into an angle. Only the ratio of
            the two is ever read, so a lens whose two numbers are not a physical sensor at all is a normal lens here.
        width: Image width [px].
        height: Image height [px].
        principal_point: ``(u, v)`` optical centre [px], or ``None`` for the centre of the image. In pixels because that
            is where a calibration states it and where the projection needs it.
        distortion: The departure from the ideal projection; :class:`Distortion` with everything zero is an ideal lens.
        angular_limit_deg: Optional cap on the angle from the optical axis [deg], the widest ray the lens is modelled
            for. ``None`` is the mode's own domain. This is how a 200-degree fisheye says 200: the mode's domain is a
            half turn, and a lens is not its domain.

    Raises:
        ValueError: If the mode is not one of :data:`PROJECTION_MODES`, a length or a resolution is not positive, the
            principal point is outside the image, the angular limit is not a positive angle, or a distortion model is
            asked for on a mode that has nowhere to put it.
    """

    mode: str
    focal_length: float
    horizontal_aperture: float
    width: int
    height: int
    principal_point: tuple[float, float] | None = None
    distortion: Distortion = field(default_factory=Distortion)
    angular_limit_deg: float | None = None

    def __post_init__(self) -> None:
        if self.mode not in PROJECTION_MODES:
            raise ValueError(
                f"projection mode {self.mode!r} is not one of {', '.join(PROJECTION_MODES)}; a lens is one of those, "
                f"and a name that is none of them is a lens with no projection"
            )
        for name, value in (("focal_length", self.focal_length), ("horizontal_aperture", self.horizontal_aperture)):
            if not math.isfinite(float(value)) or float(value) <= 0.0:
                raise ValueError(f"{name} must be a positive length and is {value!r} [m]")
        if int(self.width) < 1 or int(self.height) < 1:
            raise ValueError(f"a lens is sampled on a pixel grid and this one is {self.width}x{self.height} [px]")
        object.__setattr__(self, "width", int(self.width))
        object.__setattr__(self, "height", int(self.height))
        if self.principal_point is not None:
            u, v = (float(value) for value in self.principal_point)
            if not (math.isfinite(u) and math.isfinite(v)):
                raise ValueError(f"principal point {self.principal_point!r} is not a finite pixel coordinate")
            if not (0.0 <= u <= self.width and 0.0 <= v <= self.height):
                raise ValueError(
                    f"principal point ({u}, {v}) is outside the {self.width}x{self.height} image; an optical centre "
                    f"the sensor does not sample is a calibration for a different camera"
                )
            object.__setattr__(self, "principal_point", (u, v))
        if self.angular_limit_deg is not None:
            limit = float(self.angular_limit_deg)
            if not math.isfinite(limit) or limit <= 0.0 or limit > 360.0:
                raise ValueError(f"angular limit {self.angular_limit_deg!r} is not an angle in (0, 360] [deg]")
            object.__setattr__(self, "angular_limit_deg", limit)
        if not self.distortion.is_ideal and self.mode not in IMAGE_PLANE_MODES:
            raise ValueError(
                f"a {self.mode!r} lens was given a distortion, and distortion is defined on an image plane with a "
                f"radius from its centre: it lives on {', '.join(IMAGE_PLANE_MODES)}. An equirectangular image has no "
                f"such radius and an orthographic one has no angle"
            )
        if self.distortion.has_polynomial and self.mode not in (MODE_FISHEYE_EQUIDISTANT, *RADIAL_MODES[2:]):
            raise ValueError(
                f"the Kannala-Brandt polynomial scales an angle, so it belongs to a fisheye mode and this lens is "
                f"{self.mode!r}. For a pinhole the same departure is written as Brown-Conrady radial coefficients, "
                f"which is what radial=(k1, k2, k3) is"
            )

    # ---- the numbers a lens is read by -------------------------------------------------------------------------

    @property
    def focal_px(self) -> float:
        """Focal length in pixels [px] — what every projection's scale is.

        ``focal_length / horizontal_aperture * width``: the pinhole's focal length as a fraction of the sensor's width,
        applied to the image's width. Pixels are square, which is what a USD camera prim's vertical aperture is derived
        for, so there is one focal length in pixels and not two.
        """
        return self.focal_length / self.horizontal_aperture * self.width

    @property
    def centre(self) -> tuple[float, float]:
        """The optical centre in pixels [px] — the principal point, or the image's own centre when none was given."""
        if self.principal_point is not None:
            return self.principal_point
        return (self.width / 2.0, self.height / 2.0)

    @property
    def is_ideal(self) -> bool:
        """Whether the lens projects exactly its mode's map [-], with no distortion."""
        return self.distortion.is_ideal

    @property
    def domain_deg(self) -> float:
        """The widest angle from the optical axis this lens is modelled for [deg].

        The mode's own domain, or :attr:`angular_limit_deg` where that is narrower. Beyond it a ray has no pixel: the
        map is not injective there (an orthographic fisheye past a quarter turn, a stereographic at half a turn) or the
        lens simply was not characterised there.
        """
        domain = {
            MODE_PERSPECTIVE: 90.0,
            MODE_FISHEYE_EQUIDISTANT: 180.0,
            MODE_FISHEYE_EQUISOLID: 180.0,
            MODE_FISHEYE_STEREOGRAPHIC: 180.0,
            MODE_FISHEYE_ORTHOGRAPHIC: 90.0,
            MODE_PANORAMIC: 180.0,
            MODE_CYLINDRICAL: 180.0,
            MODE_ORTHOGRAPHIC: 180.0,
        }[self.mode]
        if self.angular_limit_deg is not None:
            return min(domain, float(self.angular_limit_deg))
        return domain

    @property
    def orthographic_extent_m(self) -> tuple[float, float]:
        """The width and height the image covers under an orthographic projection [m].

        Raises:
            ValueError: If the lens is not orthographic. The other modes' extent depends on the distance to what is
                being looked at, so there is no one number; their field of view is an angle instead.
        """
        if self.mode != MODE_ORTHOGRAPHIC:
            raise ValueError(
                f"a {self.mode!r} lens has no extent in metres: its field is an angle, and how much of the world it "
                f"covers depends on how far away the world is (see `fov_deg`). Only {MODE_ORTHOGRAPHIC} maps metres"
            )
        return (self.width / self.focal_px, self.height / self.focal_px)

    @property
    def divides_by_depth(self) -> bool:
        """Whether the projection divides by a distance [-], which is whether a point can be *behind* the camera.

        True for the pinhole, where a point at or behind the image plane has no image, and false everywhere else: the
        angular modes are defined behind the camera too (that is what half of a fisheye is), and the orthographic one
        never divides at all. A rasteriser culls on this: the near plane is a real surface for a pinhole and a
        meaningless one for a fisheye.
        """
        return self.mode == MODE_PERSPECTIVE

    @property
    def sorts_by_distance(self) -> bool:
        """Whether a painter's sort should order by distance from the eye rather than by forward distance [-].

        False for the two modes where the forward distance is the depth: the pinhole, and the orthographic one whose
        rays are parallel and along the view axis. True for the wide modes, where the forward distance is **not**
        monotone along a ray — a ray 170 degrees off the axis has a negative forward distance and is the *far* end of
        the picture — so ordering by it paints the back of a fisheye over its front.
        """
        return self.mode not in (MODE_PERSPECTIVE, MODE_ORTHOGRAPHIC)

    def covering_corners(self) -> np.ndarray:
        """Returns the frame's four rectangle corners as ``(4, 2)`` ``(u, v)`` pixel coordinates [px].

        The **rectangle's** corners and not the four corner pixels': a bound may be loose, and a pixel's centre is half a
        pixel inside the corner it belongs to, so a pinhole built on this covers every pixel with a hair to spare. They
        are where the widest direction of an angular mode's frame is (:meth:`covering_half_angle_deg`) and where its
        steepest slopes are (:func:`covering_pinhole`).
        """
        return np.array(
            [[0.0, 0.0], [float(self.width), 0.0], [0.0, float(self.height)], [float(self.width), float(self.height)]]
        )

    def covering_half_angle_deg(self) -> float:
        """Returns the widest angle from the optical axis **this lens has a ray for** [deg].

        The number a renderer that can only be given a pinhole needs, as a bound: a pinhole whose own corner sits at
        this angle contains every direction this lens has a ray for. Measured at the frame's four rectangle corners and
        clamped by :attr:`domain_deg`, and that clamp is the whole of the difference from a field of view: a corner
        *past* the lens' modelled domain is a pixel with no ray at all (:func:`hardware.sensors.rays.limitation`), so a
        mount whose frame reaches past a quarter turn has no covered direction beyond it however far its rectangle goes.
        :meth:`fov_deg` answers what the frame spans; this answers what the lens can see, and the two differ exactly
        where the frame is partly black.

        Returns:
            The angle [deg].

        Raises:
            ValueError: If the lens is orthographic. Its rays are parallel and share no origin, so a pixel's direction
                does not depend on where the pixel is and there is no angle to bound.
        """
        if self.mode == MODE_ORTHOGRAPHIC:
            raise ValueError(
                f"an orthographic lens has no angle to cover: its rays are parallel, so a pixel is a lateral offset in "
                f"metres and not a direction, and it covers {self.orthographic_extent_m[0]:.3f} x "
                f"{self.orthographic_extent_m[1]:.3f} m. A renderer that can only be given a pinhole cannot be given "
                f"this lens at all (visualization.reproject)"
            )
        _, directions, _ = self.unproject(self.covering_corners())
        angles = np.degrees(np.arccos(np.clip(directions[:, 2], -1.0, 1.0)))
        return float(min(float(np.max(angles)), float(self.domain_deg)))

    # ---- other lenses, and other ways of stating this one -------------------------------------------------------

    def at_resolution(self, width: int, height: int) -> LensModel:
        """Returns the same lens sampled at another resolution — the same picture at more or fewer pixels.

        The field of view does not move: the focal length in pixels scales with the width, so the ratio of the two is
        unchanged and a wider panel shows the same scene with more detail rather than a wider slice of it. A principal
        point moves with the grid it is stated on, in the same proportion.

        Args:
            width: New image width [px].
            height: New image height [px].

        Returns:
            The lens at the new resolution.
        """
        scale = int(width) / self.width
        principal = None if self.principal_point is None else tuple(value * scale for value in self.principal_point)
        # The optics stay in metres and the grid changes, which is the whole of it: `focal_px` then scales by the width.
        return LensModel(
            mode=self.mode,
            focal_length=self.focal_length,
            horizontal_aperture=self.horizontal_aperture,
            width=int(width),
            height=int(height),
            principal_point=principal,  # type: ignore[arg-type]
            distortion=self.distortion,
            angular_limit_deg=self.angular_limit_deg,
        )
