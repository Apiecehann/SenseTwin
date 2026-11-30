"""The other ways a lens is stated: from a field of view, and from a focal length in pixels.

Both directions of the tier's one parameterisation — ``focal_length / horizontal_aperture * width`` — solved for rather
than guessed at, because a lens quoted by its field of view and a lens quoted by its pixels are the same lens. They are
mixins of :class:`~hardware.sensors.lens_model.LensModel` so that ``LensModel.from_fov`` and
``LensModel.from_focal_px`` keep the names a caller already uses.
"""

from __future__ import annotations

import math

from hardware.sensors.lens_distortion import Distortion
from hardware.sensors.lens_modes import (
    MODE_CYLINDRICAL,
    MODE_FISHEYE_EQUIDISTANT,
    MODE_FISHEYE_EQUISOLID,
    MODE_FISHEYE_ORTHOGRAPHIC,
    MODE_FISHEYE_STEREOGRAPHIC,
    MODE_ORTHOGRAPHIC,
    MODE_PANORAMIC,
    MODE_PERSPECTIVE,
    PROJECTION_MODES,
)


class _LensConstructors:
    __slots__ = ()

    @classmethod
    def from_fov(
        cls,
        mode: str,
        fov_deg: float,
        *,
        width: int,
        height: int,
        focal_length: float = 1.0,
        principal_point: tuple[float, float] | None = None,
        distortion: Distortion | None = None,
        angular_limit_deg: float | None = None,
    ) -> LensModel:
        """Returns the lens of a given **horizontal field of view** — the focal length that gives it, solved for.

        A lens is quoted by its field of view far more often than by its focal length, and the two are one quantity: the
        focal length below is *derived*, so a lens built this way cannot state a field of view its optics disagree with.
        The pair in metres is then a unit focal length and whatever sensor width that ratio costs
        (``horizontal_aperture = width / focal_px``), because only the ratio of the two is ever read
        (:attr:`focal_px`) — the numbers are not a physical sensor, here or anywhere else in the tier.

        Args:
            mode: The projection, one of :data:`PROJECTION_MODES`. Not :data:`MODE_ORTHOGRAPHIC`: see
                :attr:`orthographic_extent_m`.
            fov_deg: The horizontal field of view [deg] the lens is to have.
            width: Image width [px].
            height: Image height [px].
            focal_length: Focal length to state the pair at [m]. Only the ratio to
                :attr:`~LensModel.horizontal_aperture` is read, so this is a unit and not a design choice.
            principal_point: Optical centre [px], or ``None`` for the image centre.
            distortion: The departure from the ideal projection; ``None`` for an ideal lens.
            angular_limit_deg: Optional cap on the modelled angle [deg]; see :attr:`angular_limit_deg`.

        Returns:
            The lens.

        Raises:
            ValueError: If the field of view is not a positive angle, or is wider than the mode can represent — a
                fisheye's map stops being injective at a half turn, and an equiprectangular image wants
                :data:`MODE_PANORAMIC` for a full circle.
        """
        angle = float(fov_deg)
        if not math.isfinite(angle) or angle <= 0.0:
            raise ValueError(f"a field of view is a positive angle and {fov_deg!r} is not [deg]")
        if mode == MODE_ORTHOGRAPHIC:
            raise ValueError(
                "an orthographic lens has no field of view to solve for: it covers "
                f"{width} / focal_px metres across, so its width in metres is what is chosen and its scale in pixels "
                f"per metre follows. Build it with `LensModel(mode='orthographic', ...)` and read "
                f"`orthographic_extent_m`"
            )
        half = math.radians(angle) / 2.0
        if mode == MODE_PERSPECTIVE:
            if angle >= 180.0:
                raise ValueError(
                    f"a pinhole cannot have a {angle:g}-degree field of view: its map is `tan`, which reaches every "
                    f"radius before a half turn and is not a projection past it. The widest a pinhole can be is an "
                    f"asymptote at 180 degrees, and a lens that wide is a fisheye"
                )
            focal_px = (width / 2.0) / math.tan(half)
        elif mode == MODE_FISHEYE_EQUIDISTANT:
            if angle > 360.0:
                raise ValueError(f"an equidistant fisheye spans a full turn at most, and {angle:g} degrees is wider")
            focal_px = (width / 2.0) / half
        elif mode == MODE_FISHEYE_EQUISOLID:
            if angle > 360.0:
                raise ValueError(f"an equisolid fisheye spans a full turn at most, and {angle:g} degrees is wider")
            focal_px = (width / 2.0) / (2.0 * math.sin(half / 2.0))
        elif mode == MODE_FISHEYE_STEREOGRAPHIC:
            if angle >= 360.0:
                raise ValueError(
                    f"a stereographic fisheye approaches a full turn as an asymptote, so {angle:g} degrees is not a "
                    f"lens: its radius is a `tan` of half the angle"
                )
            focal_px = (width / 2.0) / (2.0 * math.tan(half / 2.0))
        elif mode == MODE_FISHEYE_ORTHOGRAPHIC:
            if angle > 180.0:
                raise ValueError(
                    f"an orthographic fisheye stops at 180 degrees: its radius is `sin(theta)`, which shrinks again "
                    f"past a quarter turn, so {angle:g} degrees would fold the picture onto itself"
                )
            focal_px = (width / 2.0) / math.sin(half)
        elif mode in (MODE_PANORAMIC, MODE_CYLINDRICAL):
            if angle > 360.0:
                raise ValueError(f"a {mode} lens spans a full turn at most, and {angle:g} degrees is wider")
            focal_px = (width / 2.0) / half
        else:
            raise ValueError(f"projection mode {mode!r} is not one of {', '.join(PROJECTION_MODES)}")
        return cls(
            mode=mode,
            focal_length=float(focal_length),
            horizontal_aperture=float(focal_length) * width / focal_px,
            width=int(width),
            height=int(height),
            principal_point=principal_point,
            distortion=Distortion() if distortion is None else distortion,
            angular_limit_deg=angular_limit_deg,
        )

    @classmethod
    def from_focal_px(
        cls,
        focal_px: float,
        *,
        width: int,
        height: int,
        mode: str = MODE_PERSPECTIVE,
        principal_point: tuple[float, float] | None = None,
        distortion: Distortion | None = None,
        angular_limit_deg: float | None = None,
    ) -> LensModel:
        """Returns the lens whose scale **is** a given focal length in pixels.

        The other way round from the tier's pair, and the form a renderer already holds: a rasteriser's focal length is
        pixels, and this states it without a unit focal length and an invented sensor. The pair in metres is a focal
        length of one metre and the sensor width that ratio costs, because only the ratio is ever read
        (:attr:`focal_px`).

        Args:
            focal_px: Focal length in pixels [px]; pixels per metre instead, for :data:`MODE_ORTHOGRAPHIC`.
            width: Image width [px].
            height: Image height [px].
            mode: The projection, one of :data:`PROJECTION_MODES`.
            principal_point: Optical centre [px], or ``None`` for the image centre.
            distortion: The departure from the ideal projection; ``None`` for an ideal lens.
            angular_limit_deg: Optional cap on the modelled angle [deg]; see :attr:`angular_limit_deg`.

        Returns:
            The lens.

        Raises:
            ValueError: If the scale is not positive.
        """
        scale = float(focal_px)
        if not math.isfinite(scale) or scale <= 0.0:
            raise ValueError(f"a focal length in pixels is a positive scale and {focal_px!r} is not")
        return cls(
            mode=mode,
            focal_length=1.0,
            horizontal_aperture=int(width) / scale,
            width=int(width),
            height=int(height),
            principal_point=principal_point,
            distortion=Distortion() if distortion is None else distortion,
            angular_limit_deg=angular_limit_deg,
        )
