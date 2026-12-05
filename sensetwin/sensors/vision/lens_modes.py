"""The projection modes a lens can have, and the three groups the rest of the family reasons on.

Eight names, each one a formula rather than a family, beside the three groupings that say what a mode projects:
:data:`RADIAL_MODES` for the ones whose image coordinate is a radius, :data:`ANGULAR_MODES` for the ones that see a
view direction, and :data:`IMAGE_PLANE_MODES` for the ones a distortion model is defined on.
:data:`DISTORTION_MODELS` is the same vocabulary for the coefficients. It is a file of its own because every file
beside it reads these names and none of them owns them — :mod:`sensetwin.sensors.lens` re-exports all of it.
"""

from __future__ import annotations


MODE_PERSPECTIVE: str = "perspective"
MODE_FISHEYE_EQUIDISTANT: str = "fisheye_equidistant"
MODE_FISHEYE_EQUISOLID: str = "fisheye_equisolid"
MODE_FISHEYE_STEREOGRAPHIC: str = "fisheye_stereographic"
MODE_FISHEYE_ORTHOGRAPHIC: str = "fisheye_orthographic"
MODE_PANORAMIC: str = "panoramic"
MODE_CYLINDRICAL: str = "cylindrical"
MODE_ORTHOGRAPHIC: str = "orthographic"

RADIAL_MODES: tuple[str, ...] = (
    MODE_PERSPECTIVE,
    MODE_FISHEYE_EQUIDISTANT,
    MODE_FISHEYE_EQUISOLID,
    MODE_FISHEYE_STEREOGRAPHIC,
    MODE_FISHEYE_ORTHOGRAPHIC,
)
"""The modes whose image coordinate is a radius from the centre [-]: ``r = f * m(theta)``.

In the order of the module docstring's table, which is the order of the widest to the narrowest radius for a given
angle: every one of them is a *central* projection, so a ray direction is all the projection needs.
"""

ANGULAR_MODES: tuple[str, ...] = (*RADIAL_MODES, MODE_PANORAMIC, MODE_CYLINDRICAL)
"""The modes that project a *direction* [-]: the radial five plus the two that use the two angles separately.

The other one, :data:`MODE_ORTHOGRAPHIC`, projects a *position*: it has no perspective divide, so a point's image
coordinate does not depend on its distance and a direction alone does not describe a ray. Everything that can be said
about a view direction — a field of view, a ray through a pixel — is said about these seven.
"""

IMAGE_PLANE_MODES: tuple[str, ...] = (*RADIAL_MODES,)
"""The modes whose image is a plane and a radius from its centre [-], which is where a distortion model lives.

:class:`Distortion` is defined on these and refused on the other three: an equirectangular image has no image plane for
a radial polynomial to act on, and an orthographic one has no angle to bend.
"""

PROJECTION_MODES: tuple[str, ...] = (
    MODE_PERSPECTIVE,
    MODE_FISHEYE_EQUIDISTANT,
    MODE_FISHEYE_EQUISOLID,
    MODE_FISHEYE_STEREOGRAPHIC,
    MODE_FISHEYE_ORTHOGRAPHIC,
    MODE_PANORAMIC,
    MODE_CYLINDRICAL,
    MODE_ORTHOGRAPHIC,
)
"""Every projection mode a lens can have [-], by the name a camera config uses.

The names are this framework's own and each one is a formula, not a family: what other tools call the same map is
written down here so a lens can be moved between them without guessing.

* ``perspective`` — a pinhole. Isaac Lab's ``PinholeCameraCfg``, a real lens' distortion aside, and the one mode for
  which a single focal length states the whole projection.
* ``fisheye_equidistant`` — ``r = f theta``. Isaac Lab's ``fisheyePolynomial`` (with a zero polynomial), Rerun's and
  OpenCV's fisheye model, and the base of the Kannala-Brandt model. **Angle is proportional to radius**, which is why a
  calibration's focal length is in pixels per radian here and pixels per unit slope in perspective.
* ``fisheye_equisolid`` — ``r = 2 f sin(theta/2)``, equal-area: a solid angle maps to an equal image area, which is what
  a fisheye used for sky radiance or light measurement is. Blender's ``Fisheye Equisolid``.
* ``fisheye_stereographic`` — ``r = 2 f tan(theta/2)``, conformal: angles are preserved locally, so a small object's
  shape is undistorted anywhere in the frame. Blender's ``Fisheye Lens Polynomial`` is this with a polynomial on top.
* ``fisheye_orthographic`` — ``r = f sin(theta)``, the projection of a hemisphere onto a disc, and the only fisheye whose
  useful field stops at 180 degrees (the map is not injective past a quarter turn).
* ``panoramic`` — equirectangular: longitude and latitude, each linear in the image. Isaac Lab's
  ``fisheyeSpherical``/``omniDirectionalStereo`` are this family, and so is every 360-degree video.
* ``cylindrical`` — the same longitude, with the vertical axis a ``tan`` of the latitude, so a level panorama keeps its
  vertical lines straight. Blender's ``Cylindrical``.
* ``orthographic`` — a scene orthographic projection: lateral metres onto pixels, no divide. Blender's ``Orthographic``
  camera, and the one mode here that is not a view *direction*.
"""

DISTORTION_MODELS: tuple[str, ...] = ("brown_conrady", "kannala_brandt", "radtan")
"""What the distortion coefficients in a calibration are called, for the reader of a lens [-].

``brown_conrady`` and ``radtan`` are the same model — the second is OpenCV's name for it, and Isaac Lab's
``fisheyeRadTanThinPrism`` the third — and ``kannala_brandt`` is the equidistant mode with :attr:`Distortion.polynomial`.
"""
