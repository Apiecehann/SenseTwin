"""The rays behind the pixels: what a renderer is actually handed, and the only thing that decides what it draws.

A renderer does not take a camera. Newton's Warp ray tracer takes a **ray grid** — one origin and one direction per
pixel, in the camera's own frame — and its signature says so rather than implying it::

    SensorTiledCamera.update(state, camera_transforms, camera_rays, ...)
    RenderContext.render(model, state, camera_transforms, camera_rays, ...)

``camera_rays`` is an *argument*, shape ``(camera_count, height, width, 2)``. Nothing in the tracer generates it. What
Newton ships is one convenience generator, ``SensorTiledCamera.utils.compute_pinhole_camera_rays``, and it is what
Isaac Lab's Newton backend calls — once per camera, from ``intrinsics[:, 1, 1]``, i.e. from one focal length and the
image centre (``isaaclab_newton/renderers/newton_warp_renderer.py``).

So the projection is not a property of the tracer. It is a property of the grid, and this module builds the grid from
a :class:`~sensetwin.sensors.lens.LensModel` — every mode, the principal point, and the distortion, through the *same*
:meth:`~sensetwin.sensors.lens.LensModel.unproject` that the rest of the framework projects with. There is one
implementation of each projection, not two: a second one in Warp would be a place for them to disagree.

**The frame.** :meth:`~sensetwin.sensors.lens.LensModel.unproject` states a direction in the optical frame — ``x``
right, ``y`` up, ``z`` forward — and the tracer's camera frame is OpenGL's: ``x`` right, ``y`` up, ``z`` *backward*.
The conversion is the ``z`` sign and nothing else, and it is pinned by measurement rather than by argument:
:func:`camera_rays` of a perspective, centred, undistorted lens reproduces
``compute_pinhole_camera_rays`` to within float32 rounding (``tests/hardware/test_rays.py``), which no other sign
convention would.

**What is left of the boundary.** A lens whose sensor samples past its own modelled domain has pixels that are not
rays at all: :meth:`~sensetwin.sensors.lens.LensModel.unproject` answers a pixel beyond the domain with the domain's
edge, so those pixels would repeat one ray across a region of the frame. The grid marks them — :attr:`RayGrid.inside`,
and :meth:`RayGrid.describe` counts them — and :func:`limitation` says how many there are, what share of the frame they
are and what focal length would fit. A ray tracer cannot be told to shoot nothing, so the region is drawn black where
the frame is read instead (:func:`sensetwin.sensors.camera.frame_buffer`), and nothing here has to approximate it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import numpy as np

from sensetwin.sensors.vision.lens import MODE_ORTHOGRAPHIC, LensModel, pixel_centres

__all__ = [
    "CACHE_SIZE",
    "RayGrid",
    "camera_rays",
    "limitation",
    "ray_grid",
]

CACHE_SIZE: int = 8
"""How many grids :func:`ray_grid` keeps [-].

A grid is one origin and one direction per pixel — 6 MB at 480x270 in float64 — and is computed once per camera,
then read twice (once by the check, once by the renderer). Eight covers a scene's cameras with room for a test that
walks every mode; the cost of a miss is 2-160 ms at this tier and up to 2 s at 960x540 (measured).
"""

_DEPTH_SIGN: np.ndarray = np.array([1.0, 1.0, -1.0])
"""Optical frame to the tracer's camera frame [-]: ``z`` forward becomes ``z`` backward, and nothing else moves."""


@dataclass(frozen=True, slots=True)
class RayGrid:
    """One origin and one direction per pixel, plus which pixels the lens has a ray for at all.

    The arrays are **read-only by convention**: :func:`ray_grid` hands the same grid to every caller that asks for the
    same lens, so a caller that writes to one changes what another sees.

    Attributes:
        lens: The lens the grid was built from.
        origins: ``(height, width, 3)`` ray origins in the optical frame [m], row-major from the top-left pixel.
        directions: ``(height, width, 3)`` unit ray directions in the optical frame [-].
        inside: ``(height, width)`` whether each pixel lies within the lens' modelled domain. A pixel outside it still
            has a direction, and that direction is the domain's edge rather than the pixel's ray — which is why every
            reader masks those pixels black (:func:`sensetwin.sensors.camera.frame_buffer`) instead of drawing them.
    """

    lens: LensModel
    origins: np.ndarray
    directions: np.ndarray
    inside: np.ndarray

    @property
    def shape(self) -> tuple[int, int]:
        """The image size the grid was built on, ``(height, width)`` [px]."""
        return (self.lens.height, self.lens.width)

    @property
    def pixels(self) -> int:
        """How many pixels the grid holds [-], which is ``width * height``."""
        return self.lens.width * self.lens.height

    @property
    def outside(self) -> int:
        """How many pixels the lens has no ray for [-]; zero for a lens that fits its own sensor."""
        return int(self.inside.size - int(np.count_nonzero(self.inside)))

    @property
    def outside_share(self) -> float:
        """The fraction of the frame that is not a ray [-]; ``0.0`` for a lens that fits its own sensor."""
        return self.outside / self.pixels

    def describe(self) -> str:
        """Returns a one-line description of the grid, for a log or a caption.

        The lens' own description plus the one thing the grid adds: how much of the frame the lens actually has a ray
        for, and only when that is not all of it.
        """
        text = self.lens.describe()
        if self.outside:
            return f"{text}, {self.outside} of {self.pixels} pixels outside its domain"
        return text


def ray_grid(lens: LensModel) -> RayGrid:
    """Returns the lens' rays, computed once per lens and kept.

    Args:
        lens: The lens to build the grid from.

    Returns:
        The grid, ``lens.height`` by ``lens.width``.
    """
    return _cached_grid(_key(lens), lens)


def camera_rays(lens: LensModel, *, count: int = 1, device: str | None = None) -> Any:
    """Returns the lens' rays in the layout a renderer takes: ``(count, height, width, 2)`` of ``vec3f``.

    Origins and directions, in the tracer's camera frame (see the module docstring), contiguous and float32 because
    that is the tracer's own dtype. The array is built on the host and copied once; the grid itself never changes, so
    nothing here is on a render path.

    Args:
        lens: The lens to draw through.
        count: How many cameras share the grid [-]. Isaac Lab builds one camera sensor per view, so this is 1 in a
            run; a caller laying out several cameras with the same lens asks for them in one array.
        device: Warp device, e.g. ``"cuda:0"``. ``None`` is warp's current device.

    Returns:
        The ray array, origins in ``[..., 0]`` and directions in ``[..., 1]``.

    Raises:
        ValueError: If ``count`` is not positive.
    """
    import warp as wp

    if count < 1:
        raise ValueError(f"a ray grid is shared by at least one camera and count is {count}")
    grid = ray_grid(lens)
    rays = np.empty((count, lens.height, lens.width, 2, 3), dtype=np.float32)
    rays[:, :, :, 0, :] = (grid.origins * _DEPTH_SIGN).reshape(lens.height, lens.width, 3)
    rays[:, :, :, 1, :] = (grid.directions * _DEPTH_SIGN).reshape(lens.height, lens.width, 3)
    return wp.array(rays, dtype=wp.vec3f, device=device)


def limitation(lens: LensModel) -> str:
    """What part of the frame this lens has no ray for, or the empty string when it covers all of it.

    The tracer draws any projection it is handed rays for, so what is left is not a projection the tracer lacks: it is
    a **frame the lens has no rays for**. A lens whose sensor samples past its own modelled domain — a fisheye whose
    image circle is smaller than the sensor, a pinhole at a focal length whose corners pass a quarter turn — has pixels
    that are not directions. Those pixels are drawn black rather than approximated
    (:func:`sensetwin.sensors.camera.frame_buffer`), and this is the sentence that says how much of the frame that is and
    what focal length would avoid it: a run prints it for every view it carries, so a frame that is a third black is a
    stated fact rather than something a person notices in a video.

    Args:
        lens: The lens to describe.

    Returns:
        One sentence naming the pixels the lens has no ray for and the focal length that would fit the frame, or ``""``.
    """
    grid = ray_grid(lens)
    if not grid.outside:
        return ""
    reach = _shortest_focal_px(lens)
    return (
        f"the {lens.mode!r} projection covers {lens.domain_deg:g} deg from the optical axis and this sensor samples "
        f"past it at {grid.outside} of {grid.pixels} pixels ({100.0 * grid.outside_share:.2f} % of the frame, from "
        f"{_first_outside_radius(grid):.1f} px from the centre), where it has no ray to send and the frame is black. A "
        f"focal length of at least {reach:.1f} px puts the whole frame inside the projection; f={lens.focal_px:.1f} px "
        f"is what this lens states"
    )


def _key(lens: LensModel) -> tuple:
    """Returns a hashable identity for a lens, for the grid cache."""
    return (
        lens.mode,
        lens.focal_length,
        lens.horizontal_aperture,
        lens.width,
        lens.height,
        lens.principal_point,
        lens.distortion.radial,
        lens.distortion.tangential,
        lens.distortion.polynomial,
        lens.angular_limit_deg,
    )


@lru_cache(maxsize=CACHE_SIZE)
def _cached_grid(key: tuple, lens: LensModel) -> RayGrid:
    """Returns the grid for a lens, one entry per distinct lens [-].

    Keyed on the lens' own numbers rather than on its identity, because a caller that rebuilds the same lens — a
    config read twice, a test that constructs one per case — is asking the same question and the answer is 2-160 ms.

    Args:
        key: The lens' numbers, which is what the cache is keyed on.
        lens: The lens itself, which the key cannot reconstruct.

    Returns:
        The grid.
    """
    del key  # present only so the cache has a hashable key; the lens is the argument that matters
    origins, directions, inside = lens.unproject(pixel_centres(lens))
    return RayGrid(
        lens=lens,
        origins=origins.reshape(lens.height, lens.width, 3),
        directions=directions.reshape(lens.height, lens.width, 3),
        inside=inside.reshape(lens.height, lens.width),
    )


def _first_outside_radius(grid: RayGrid) -> float:
    """Returns the distance from the optical centre of the nearest pixel with no ray [px]."""
    outside = ~grid.inside
    if not outside.any():
        return 0.0
    rows, columns = np.nonzero(outside)
    centre_u, centre_v = grid.lens.centre
    distances = np.hypot(columns + 0.5 - centre_u, rows + 0.5 - centre_v)
    return float(distances.min())


def _shortest_focal_px(lens: LensModel) -> float:
    """Returns the shortest focal length in pixels whose whole frame lies inside the lens' domain [px].

    The domain's widest radius, scaled from the corner the sensor actually reaches: a lens is sampled on a grid, so
    the number that matters is the corner pixel's radius and not the sensor's diagonal. An :data:`MODE_ORTHOGRAPHIC`
    sensor has no radius and is never outside, so it never reaches here.
    """
    centre_u, centre_v = lens.centre
    corner = math.hypot(max(centre_u, lens.width - centre_u), max(centre_v, lens.height - centre_v))
    reach = lens.domain_radius()
    if reach <= 0.0:
        return lens.focal_px
    return corner / reach
