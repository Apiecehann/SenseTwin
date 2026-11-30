"""What a camera's lens does to the light: which projection, how long, how wide, and how bent.

A :class:`~hardware.sensors.camera.CameraMount` is a rigid transform *and* a lens, and this module is the second half.
Until now the lens was two numbers (``focal_length`` and ``horizontal_aperture``) read as a ratio, which describes
exactly one projection: a pinhole. This module describes the whole of a lens — the **projection mode**, the **focal
length**, the **field of view**, the **principal point**, and the **distortion** — and it implements every mode's
projection in closed form, so a lens is a thing that can be *used* rather than a thing that is written down.

**The one parameterisation, and why the field of view is not a fourth field.** The tier's pair is kept:
``focal_length / horizontal_aperture * width`` is the focal length in pixels, and that is what every mode's scale is.
A field of view stated *beside* a focal length would be a second knob for one quantity, and the two would disagree the
first time somebody set both; so the field of view is a **derived** quantity (:meth:`LensModel.fov_deg`) with a named
constructor for the other direction (:meth:`LensModel.from_fov`). A lens that is specified by its field of view is a
lens whose focal length was chosen to give it, which is the same lens.

**The eight modes are eight maps from an angle to a radius.** Write ``theta`` for the angle between a ray and the
optical axis and ``f`` for the focal length in pixels. The radial modes put a ray at ``r = f * m(theta)`` from the image
centre, where ``m`` is the mode's own map:

=========== ================== ==================================== ==========================
mode        ``m(theta)``       inverse ``theta``                    domain
=========== ================== ==================================== ==========================
perspective ``tan(theta)``     ``atan(r/f)``                        ``theta < 90``
equidistant ``theta``          ``r/f``                              ``theta <= 180``
equisolid   ``2 sin(theta/2)`` ``2 asin(r/2f)``                     ``theta <= 180``
stereographic ``2 tan(theta/2)`` ``2 atan(r/2f)``                   ``theta < 180``
orthographic ``sin(theta)``    ``asin(r/f)``                        ``theta <= 90``
=========== ================== ==================================== ==========================

and the two projections that are not radial put the two angles on the two axes independently:

============ ========================================= ==========================
mode         image coordinates                          inverse
============ ========================================= ==========================
panoramic    ``u = f * lon``, ``v = -f * lat``          ``lon = u/f``, ``lat = v/f``
cylindrical  ``u = f * lon``, ``v = -f * tan(lat)``     ``lat = atan(v/f)``
============ ========================================= ==========================

where ``lon = atan2(x, z)`` is the longitude and ``lat = asin(y)`` the latitude of the ray direction. A *panoramic*
lens is the equirectangular one — the projection a 360-degree video is stored in, ``f = width / 2 pi`` for a full turn
— and a *cylindrical* one is the same horizontally with the vertical axis stretched by ``tan``. And the eighth mode is
not a map from an angle at all: :data:`MODE_ORTHOGRAPHIC` is a *scene* orthographic projection, where the image
coordinate is a lateral distance in metres scaled by ``focal_px`` (pixels per metre) with no perspective divide, so its
"field of view" is a width in metres (:attr:`LensModel.orthographic_extent_m`). Those are the modes a lens can be; the
literature's other names resolve onto them and are spelled out in :data:`PROJECTION_MODES`.

**Distortion is applied where a calibration writes it.** :class:`Distortion` carries a Brown-Conrady radial and
tangential model on the image plane — the OpenCV convention, so a calibration file's ``k1 k2 p1 p2 k3`` go in unchanged
— and a Kannala-Brandt polynomial on the *angle*, which is the same model Isaac Lab's ``fisheyeKannalaBrandtK3`` names,
and which with the equidistant mode is exactly the Kannala-Brandt model (``r = f * theta * (1 + k1 theta^2 + ...)``).
Both are applied to the **ideal** point on the way in and removed on the way out, which is the direction OpenCV's
``projectPoints``/``undistortPoints`` are written in, so a coefficient measured for one of these modes can be pasted
into the other tooling in either direction.

**What this module does not decide: what a renderer is given.** A lens here is optics and nothing else — a projection,
a scale, a principal point and a distortion. A renderer is handed **rays**, and which rays a lens implies is
:mod:`hardware.sensors.rays`' question, including whether the lens has a ray for every pixel the sensor samples. The
split is deliberate: the same lens is drawn by the state rasteriser (:mod:`visualization.software`, which projects
points itself), by reprojecting an already-rendered frame (:mod:`visualization.reproject`), and by Newton's Warp ray
tracer, and only the last of the three is given a ray grid at all.

**This file is the face of the lens family.** The projection modes and their groups are
:mod:`hardware.sensors.lens_modes`; the distortion models and their inverse are
:mod:`hardware.sensors.lens_distortion`; the dataclass, its fields and its refusals are
:mod:`hardware.sensors.lens_model`, whose projection and field of view are
:mod:`hardware.sensors.lens_projection`, whose named constructors are
:mod:`hardware.sensors.lens_constructors`, and whose written forms are
:mod:`hardware.sensors.lens_serialization`; and what a renderer can be given — the pixel grid, the prim test, the
covering pinhole and the map between two lenses — is :mod:`hardware.sensors.lens_cover`. Every name above is
re-exported here.
"""

from __future__ import annotations

__all__ = [
    "ANGULAR_MODES",
    "DISTORTION_MODELS",
    "Distortion",
    "IMAGE_PLANE_MODES",
    "LensModel",
    "MAX_COVER_HALF_ANGLE_DEG",
    "MODE_CYLINDRICAL",
    "MODE_FISHEYE_EQUIDISTANT",
    "MODE_FISHEYE_EQUISOLID",
    "MODE_FISHEYE_ORTHOGRAPHIC",
    "MODE_FISHEYE_STEREOGRAPHIC",
    "MODE_ORTHOGRAPHIC",
    "MODE_PANORAMIC",
    "MODE_PERSPECTIVE",
    "PROJECTION_MODES",
    "RADIAL_MODES",
    "cover_magnification",
    "covering_pinhole",
    "needs_resample",
    "pixel_centres",
    "pixel_map",
]

from hardware.sensors.lens_cover import (
    MAX_COVER_HALF_ANGLE_DEG,
    pixel_centres,
    needs_resample,
    covering_pinhole,
    cover_magnification,
    pixel_map,
)
from hardware.sensors.lens_distortion import _check_pair, Distortion
from hardware.sensors.lens_model import LensModel
from hardware.sensors.lens_modes import (
    MODE_PERSPECTIVE,
    MODE_FISHEYE_EQUIDISTANT,
    MODE_FISHEYE_EQUISOLID,
    MODE_FISHEYE_STEREOGRAPHIC,
    MODE_FISHEYE_ORTHOGRAPHIC,
    MODE_PANORAMIC,
    MODE_CYLINDRICAL,
    MODE_ORTHOGRAPHIC,
    RADIAL_MODES,
    ANGULAR_MODES,
    IMAGE_PLANE_MODES,
    PROJECTION_MODES,
    DISTORTION_MODELS,
)
from hardware.sensors.lens_projection import _ANGLE_TOLERANCE, _INVERSE_TOLERANCE
