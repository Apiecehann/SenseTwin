"""The half of a lens a renderer can be given: the pixel grid, what a camera prim can state, and the covering pinhole.

A backend that reads a camera prim cannot carry most lenses, so it is handed the widest-field pinhole that contains the
mount's whole frame (:func:`covering_pinhole`), told what that costs (:func:`cover_magnification`), and the frame is
moved into the mount's lens by :func:`pixel_map`. What each of them reads is the lens' own arithmetic
(:mod:`sensetwin.sensors.lens_projection`), and they live here rather than on the class because none of them is a
statement about one lens.
"""

from __future__ import annotations

import numpy as np

from sensetwin.sensors.vision.lens_model import LensModel
from sensetwin.sensors.vision.lens_modes import ANGULAR_MODES, MODE_ORTHOGRAPHIC, MODE_PERSPECTIVE


MAX_COVER_HALF_ANGLE_DEG: float = 75.0
"""How wide a covering pinhole may be, as the angle from its axis to its own corner [deg].

A renderer that can only be given a pinhole is handed the widest-field one that contains the whole of the mount's frame
(:func:`covering_pinhole`), and this is where that pinhole stops being one. A pinhole spends its pixels by ``tan`` and a
wide lens spends them by the angle, so the covering pinhole's rim is ``sec^2`` of its half angle finer than its centre —
**14.93** at this angle — and every one of those pixels is spent on the mount's rim: the mount's centre is resampled
from a region :func:`cover_magnification` times smaller in area, which is **8.11** at the cap. Past it the delivered
lens' centre is a magnified crop of the pinhole's rather than a picture of the scene, and the honest answer is to refuse
the lens and name both angles instead of drawing one. A pinhole's own domain is a quarter turn, so the cap is this
module's rule and not the projection's; at this tier's 480x270 grid it admits an **equidistant fisheye 130.7 degrees
across** and refuses the next one up, which are the boundaries ``tests/hardware/test_lens.py`` pins.
"""


# ---- the grid a lens is sampled on -------------------------------------------------------------------------------


def pixel_centres(lens: LensModel) -> np.ndarray:
    """Returns every pixel's centre as ``(width * height, 2)`` ``(u, v)`` coordinates [px], row-major.

    The ``+ 0.5`` is the pixel's **centre** and not its corner, and it is the one convention every renderer here is
    written in: ``newton.sensors.SensorTiledCamera.compute_pinhole_camera_rays`` samples
    ``u = (px + 0.5) / width - 0.5``, the ray grid a run draws from is this function's output through
    :meth:`LensModel.unproject` (:mod:`sensetwin.sensors.rays`), and a reprojection samples its target at these
    coordinates too (:func:`visualization.reproject.reproject`). A renderer written in the corner instead is half a
    pixel out against every other one — invisible in an identity, visible the moment two renderers are compared.

    Here rather than beside the ray grid because it is a statement about the *sensor*: a lens owns its width, its height
    and its optical centre, so it owns the grid those three describe.

    Args:
        lens: The lens whose sensor is sampled.

    Returns:
        The pixel centres, ``v`` increasing downwards.
    """
    rows, columns = np.mgrid[0 : lens.height, 0 : lens.width]
    return np.stack([columns.ravel() + 0.5, rows.ravel() + 0.5], axis=1)


# ---- a lens a renderer can be given, and the map between two of them -------------------------------------------


def needs_resample(lens: LensModel) -> bool:
    """Returns whether a renderer that reads a camera **prim** would draw something other than this lens [-].

    A USD camera prim states a focal length, a sensor width and (here) nothing else, so the lenses it *is* are the
    centred, ideal pinholes. Everything else is a lens the prim cannot carry and a frame drawn through it would be the
    wrong picture under the mount's name: another projection, a calibration's radial or angular distortion, or an
    optical centre off the grid's middle.

    Asked of the lens rather than of the run, which is the point: a task that re-lenses one view of two resamples one
    camera and not the other, and a lens the prim can state exactly is handed over untouched instead of being pushed
    through an identity resample.

    Args:
        lens: The lens a mount states.

    Returns:
        Whether a prim-reading renderer needs the frame resampled into this lens.
    """
    return lens.mode != MODE_PERSPECTIVE or not lens.is_ideal or lens.principal_point is not None


def covering_pinhole(lens: LensModel) -> LensModel:
    """Returns the **widest-field pinhole** that contains the whole of `lens`' frame.

    The lens a prim-reading renderer is actually given. It is not built from the frame's corner angle — that would put
    the mount's *furthest direction* at the pinhole's corner, and a rectangle's far corner is not one direction on both
    axes — but from the frame's steepest **slopes**: a centred pinhole of focal length ``f`` sees a direction exactly
    when ``|x/z| <= (width/2)/f`` and ``|y/z| <= (height/2)/f``, so the covering one is the shortest ``f`` satisfying
    both over the frame's corners, which is where those slopes are largest. The construction is exact — the pinhole
    touches the frame on whichever axis binds first — and it is why an off-centre principal point costs focal length
    even though it changes no angle: the offsets are steeper on one axis than a centred grid's.

    **The covering pinhole of a centred ideal pinhole is that pinhole**, exactly: its slopes are ``(width/2)/f`` and
    ``(height/2)/f`` by definition, so ``f`` solves back to the lens' own and a renderer handed it draws the mount
    unchanged.

    Args:
        lens: The lens to cover.

    Returns:
        A centred, ideal :data:`MODE_PERSPECTIVE` lens at `lens`' resolution.

    Raises:
        ValueError: If the lens is orthographic (no angle to cover and no slope to bound), or its frame reaches wider
            than :data:`MAX_COVER_HALF_ANGLE_DEG` — a pinhole that wide wastes its resolution on the frame's rim, and
            past this the lens is refused with both angles named rather than drawn from a magnified centre.
    """
    angle = lens.covering_half_angle_deg()
    if angle > MAX_COVER_HALF_ANGLE_DEG:
        raise ValueError(
            f"a {lens.mode!r} lens whose frame reaches {angle:.2f} deg from the optical axis cannot be drawn by a "
            f"renderer that reads a camera prim: it would need a {2.0 * angle:.2f}-degree pinhole, and this tier caps "
            f"the covering pinhole at {2.0 * MAX_COVER_HALF_ANGLE_DEG:.0f} degrees because past it the mount's centre "
            f"is a magnified crop of the pinhole's rather than a picture of the scene. A narrower field of view, or the "
            f"ray tracer, which is handed the lens itself"
        )
    # The corners' own directions are in the optical frame, so `x/z` and `y/z` are the slopes a pinhole's rectangle
    # bounds. Only a corner whose direction is at or past a quarter turn has no slope, and that corner is above the cap
    # and has already been refused.
    _, directions, _ = lens.unproject(lens.covering_corners())
    slope_x = float(np.max(np.abs(directions[:, 0] / directions[:, 2])))
    slope_y = float(np.max(np.abs(directions[:, 1] / directions[:, 2])))
    focal_px = min(0.5 * lens.width / slope_x, 0.5 * lens.height / slope_y)
    return LensModel.from_focal_px(focal_px, width=lens.width, height=lens.height)


def cover_magnification(lens: LensModel) -> float:
    """Returns how much a covering pinhole magnifies `lens`' **centre** [-], in area.

    A pinhole spends its pixels by ``tan`` and a wide lens spends them by the angle, so the two agree only at the
    optical axis: the pinhole renders the axis at :attr:`~LensModel.focal_px` pixels per radian and the mount's lens
    asks for its own, and the resample therefore magnifies whatever is near the axis by the ratio of the two — this
    function, squared. It is the whole of what this route costs, and it is the number
    :data:`MAX_COVER_HALF_ANGLE_DEG` is set against: exactly ``1.0`` for a lens the prim states (which needs no
    covering), and **8.13** for the widest lens the cap admits, so nothing the tier will draw magnifies its centre by
    more than a factor of eight in area.

    Args:
        lens: The lens whose covering pinhole is measured.

    Returns:
        The area magnification [-]. Below ``1.0`` for a lens narrower than its own covering pinhole — a 60-degree
        fisheye at this tier's grid is 0.88 — where the pinhole rendered the axis *finer* than the mount asks for.
    """
    return (lens.focal_px / covering_pinhole(lens).focal_px) ** 2


def pixel_map(source: LensModel, target: LensModel) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Returns where each pixel of `target` samples `source`.

    The one implementation of "the same instant seen through another lens", and it is the direction the map is written
    in for a reason: one ray per **target** pixel leaves no hole and costs one ray per output pixel, where a map from
    source to target would have to handle several source pixels landing on one.

    The coordinates are **indices into `source`'s pixel grid** — the pixel's own centre is at its integer index, which is
    the convention every renderer here samples at (:func:`pixel_centres`) — and they may fall outside the frame: `seen`
    is what says whether a given one is a sample at all.

    Args:
        source: The lens the frame was drawn through.
        target: The lens to view it through.

    Returns:
        ``(columns, rows, seen)``: two ``(target.height * target.width,)`` float arrays of fractional indices into
        `source`, row-major, and a ``(target.height * target.width,)`` bool mask that is ``False`` for a pixel whose ray
        the source lens has no pixel for — outside its field of view, behind a pinhole, past the angle it was
        characterised to, or within half a pixel of the frame's own border. A caller fills those rather than stretching
        the nearest edge pixel across them.

    Raises:
        ValueError: If either lens is orthographic. Its rays are parallel, so a pixel does not name a ray direction and
            a direction does not name a distance. A caller with an error type of its own — a viewer's
            ``ReprojectionError`` — checks first and raises that instead.
    """
    for role, lens in (("source", source), ("target", target)):
        if lens.mode == MODE_ORTHOGRAPHIC:
            raise ValueError(
                f"the {role} lens is an orthographic projection and a 2-D frame cannot be reprojected through it: its "
                f"rays are parallel, so a pixel does not name a ray direction and a direction does not name a distance. "
                f"Draw an orthographic frame where the geometry still has three dimensions (visualization.software), or "
                f"reproject between two of {', '.join(ANGULAR_MODES)}"
            )
    # A unit step along the ray is enough for every angular projection — the image point depends on the direction alone
    # — which is what makes this independent of how far away the frame was taken.
    _, directions, target_ok = target.unproject(pixel_centres(target))
    projected, _, source_ok = source.project(directions)
    seen = target_ok & source_ok
    # Half a pixel of slack at the border, because a sampler's boundary is the *nearest* pixel: a ray that lands within
    # half a pixel of the frame is a ray the border pixel saw, and a strict bound would drop the frame's own edge pixels
    # to rounding — an exact resample would come back with a one-pixel black border it did not have.
    seen &= (projected[:, 0] >= 0.0) & (projected[:, 0] <= source.width)
    seen &= (projected[:, 1] >= 0.0) & (projected[:, 1] <= source.height)
    # A pixel's value sits at its centre, so a location in the projection's coordinates becomes an index by subtracting
    # that half pixel. Everything above is in the projection's coordinates, the convention `project`/`unproject` are
    # written in.
    return projected[:, 0] - 0.5, projected[:, 1] - 0.5, seen
