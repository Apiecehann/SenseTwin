"""A trial's tool path, the numbers it answers with, and the two cameras that frame it.

The half of :mod:`visualization.track` that is arithmetic rather than ink: :class:`ToolPath` and the checks it makes of
what it was handed, the plan and perspective framings, and the distances and rates :func:`path_numbers` reports. It
draws nothing and so imports no image library, and the drawing half imports it rather than the other way round.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from sensetwin.sensors.vision.lens import MODE_ORTHOGRAPHIC, MODE_PERSPECTIVE, LensModel
from sensetwin.learning.visualization.software import Camera


_MIN_COVER_M: float = 0.02
"""Smallest world extent a plan view covers [m], so a path that never moved still gets a legible scale."""

_MIN_RADIUS_M: float = 0.01
"""Smallest bounding-sphere radius a view is framed on [m], for the same reason."""

_FIT_PASSES: int = 4
"""How many times a perspective view re-solves its distance before it gives up [-].

The bounding-sphere distance is *safe* and not *tight*: it holds a sphere of the path's own diagonal, and a path that
is long in one direction and thin in the others leaves most of the frame empty. Each pass measures what the path
actually covers in pixels and moves the eye by the factor it is out by; two passes are enough in practice and the loop
is capped rather than trusted, because a projection whose extent did not scale with distance would not converge.
"""

_FIT_FILL: float = 0.9
"""Fraction of the frame a fitted perspective view is allowed to fill [-]. Not 1.0: a path that touches the edge reads as
clipped, and an orientation tick is drawn past its own point."""

_PLAN_DISTANCE_M: float = 10.0
"""How far the plan view's eye stands above the path [m]. A formality: an orthographic projection does not divide by
depth, so the distance decides nothing about the picture — only which way the sort key runs, and there is no sort."""


class TrackError(RuntimeError):
    """A path cannot be drawn from what the caller holds, and the message says which thing is missing."""


@dataclass(frozen=True, slots=True)
class ToolPath:
    """One trial's tool path: where the tool point was, and which way it pointed.

    Named ``ToolPath`` rather than ``Path`` on purpose: every caller of this module also spells ``pathlib.Path``, and a
    class named ``Path`` beside that import is a silent shadowing — the first caller to write ``Path(args.recording)``
    built a tool path out of a file name, and the error it raised was about floats.

    Attributes:
        positions: ``(T, 3)`` tool positions [m, world], one per recorded step, in the order the run took them.
        axes: ``(T, 3)`` unit directions to draw the orientation tick along, one per step — the tool's local ``+z`` for
            a path built from tool poses, which is the approach axis. ``None`` draws no ticks, which is the honest
            answer for a path whose orientations were not recovered.
        steps: ``(T,)`` control step index of each point [-] (``None`` for a caller that did not keep them).
        times: ``(T,)`` simulated seconds of each point [s] (``None`` for a caller with no timeline).
    """

    positions: np.ndarray
    axes: np.ndarray | None = None
    steps: np.ndarray | None = None
    times: np.ndarray | None = None

    def __post_init__(self) -> None:
        positions = np.asarray(self.positions, dtype=float)
        if positions.ndim != 2 or positions.shape[1] != 3:
            raise ValueError(f"a path is (T, 3) positions in metres and this one is {positions.shape}")
        if len(positions) == 0:
            raise ValueError("a path has at least one point; an empty one is a trial with no row to draw")
        if not np.isfinite(positions).all():
            raise ValueError(
                "a path holds non-finite positions: a state that was not measured is not a point at the origin, and "
                "drawing it as one would invent a spike the trial never made"
            )
        object.__setattr__(self, "positions", positions)
        count = len(positions)
        if self.axes is not None:
            axes = np.asarray(self.axes, dtype=float)
            if axes.shape != (count, 3):
                raise ValueError(f"a path's axes are ({count}, 3) — one direction per point — and these are {axes.shape}")
            object.__setattr__(self, "axes", axes)
        for name in ("steps", "times"):
            value = getattr(self, name)
            if value is None:
                continue
            # A column and a flat vector are the same statement — one value per point — and both are accepted, so a
            # caller that sliced one column off a (T, 1) channel does not have to reshape it first.
            array = np.asarray(value)
            if array.shape not in ((count,), (count, 1)):
                raise ValueError(f"a path's {name} is one value per point ({count},) and this one is {array.shape}")
            object.__setattr__(self, name, array.reshape(-1))

    @property
    def count(self) -> int:
        """How many points the path holds [-], which is how many rows of the trial it was built from."""
        return int(len(self.positions))

    def upto(self, count: int) -> ToolPath:
        """Returns the path's first ``count`` points — the trail a still is drawn with.

        A picture at one step of a trial shows where the hand had been by then, and not where it was going to go: a
        track drawn whole on every frame of a run is a spoiler that makes the frames hard to read in order.

        Args:
            count: How many points to keep [-]. Clamped to at least one point, because a trail with nothing in it is
                not a picture.

        Returns:
            The shorter path.
        """
        keep = max(1, min(int(count), self.count))
        return ToolPath(
            positions=self.positions[:keep],
            axes=None if self.axes is None else self.axes[:keep],
            steps=None if self.steps is None else self.steps[:keep],
            times=None if self.times is None else self.times[:keep],
        )

    def extent(self) -> np.ndarray:
        """Returns the path's span along each world axis [m], as ``(3,)``."""
        return self.positions.max(axis=0) - self.positions.min(axis=0)

    def diagonal(self) -> float:
        """Returns the diagonal of the path's bounding box [m] — how big the motion was, in one number."""
        return float(np.linalg.norm(self.extent()))


def _centre_and_radius(path: ToolPath) -> tuple[np.ndarray, float]:
    """Returns the centre of the path's bounding box [m] and the radius that holds every point [m]."""
    low = path.positions.min(axis=0)
    high = path.positions.max(axis=0)
    return 0.5 * (low + high), max(0.5 * float(np.linalg.norm(high - low)), _MIN_RADIUS_M)


def plan_camera(path: ToolPath, *, width: int, height: int, margin: float = 0.15) -> Camera:
    """Returns a camera looking straight down at the path through an orthographic lens.

    The picture is a drawing at a scale: an orthographic lens maps lateral metres onto pixels with no perspective
    divide, so a shape in it is the shape the tool made, whatever its height. The scale is solved from the path's own
    extent plus ``margin`` of it, and from both of the image's dimensions rather than its width alone — a wide panel and
    a square one of the same pixel width cover different world extents at one scale, and framing by the width only is
    how a path ends up clipped at the top.

    Args:
        path: The path to frame.
        width: Image width [px].
        height: Image height [px].
        margin: Fraction of the path's own extent to leave as border on each side [-].

    Returns:
        The camera, whose ``up`` is the world's ``+y`` so the picture has a stated orientation rather than a fallback's.
    """
    centre, _ = _centre_and_radius(path)
    span = path.extent()
    cover_x = max(float(span[0]) * (1.0 + float(margin)), _MIN_COVER_M)
    cover_y = max(float(span[1]) * (1.0 + float(margin)), _MIN_COVER_M)
    focal_px = min(int(width) / cover_x, int(height) / cover_y)
    lens = LensModel(
        mode=MODE_ORTHOGRAPHIC,
        # A unit focal length over whatever sensor width that ratio costs: only the ratio is ever read
        # (`LensModel.focal_px`), which is the same pair `LensModel.from_fov` builds for the other direction.
        focal_length=1.0,
        horizontal_aperture=int(width) / focal_px,
        width=int(width),
        height=int(height),
    )
    return Camera(
        eye=(float(centre[0]), float(centre[1]), float(centre[2]) + _PLAN_DISTANCE_M),
        lookat=(float(centre[0]), float(centre[1]), float(centre[2])),
        width=int(width),
        height=int(height),
        up=(0.0, 1.0, 0.0),
        lens=lens,
    )


def perspective_camera(
    path: ToolPath,
    *,
    width: int,
    height: int,
    fov_deg: float = 45.0,
    margin: float = 1.15,
    azimuth_deg: float = -52.0,
    elevation_deg: float = 30.0,
) -> Camera:
    """Returns a camera up and back from the path, framed so the whole of it is in the picture.

    The path is framed by its **bounding sphere** first and then tightened: the camera stands at a stated azimuth and
    elevation, so the path's own axes are at an angle to the image and a box-fitted distance would clip a corner. The
    distance a sphere of radius ``r`` needs in a cone of half-angle ``theta`` is ``r / sin(theta)``; that distance is
    safe and loose, so each further pass measures how much of the frame the path actually covers and moves the eye by
    the factor it is out by, up to :data:`_FIT_FILL`.

    The default viewpoint is the side of the workspace the **scene camera** stands on (azimuth -52 degrees, elevation
    30: the scene entry's own direction in polar form, stated in the task sheet rather than in the tier —
    ``examples/configs/move-cup.yml``), so a path seen here is a path seen from where the task's own camera saw it, from
    further out.

    Args:
        path: The path to frame.
        width: Image width [px].
        height: Image height [px].
        fov_deg: Horizontal field of view of the framing lens [deg].
        margin: Factor on the distance the bounding sphere needs [-]. ``1.0`` touches the sphere's silhouette.
        azimuth_deg: Where to stand, in the world's ``x-y`` plane, from the world's ``+x`` [deg].
        elevation_deg: How high to stand above that plane [deg].

    Returns:
        The camera.
    """
    centre, radius = _centre_and_radius(path)
    lens = LensModel.from_fov(MODE_PERSPECTIVE, float(fov_deg), width=int(width), height=int(height))
    half_h = math.atan((int(width) / 2.0) / lens.focal_px)
    half_v = math.atan((int(height) / 2.0) / lens.focal_px)
    distance = radius / math.sin(min(half_h, half_v)) * float(margin)
    azimuth = math.radians(float(azimuth_deg))
    elevation = math.radians(float(elevation_deg))
    direction = np.array(
        [
            math.cos(elevation) * math.cos(azimuth),
            math.cos(elevation) * math.sin(azimuth),
            math.sin(elevation),
        ]
    )

    def placed(stand: float) -> Camera:
        """Returns the camera at one distance along the view direction."""
        eye = centre + direction * stand
        return Camera(
            eye=(float(eye[0]), float(eye[1]), float(eye[2])),
            lookat=(float(centre[0]), float(centre[1]), float(centre[2])),
            width=int(width),
            height=int(height),
            up=(0.0, 0.0, 1.0),
            lens=lens,
        )

    for _ in range(_FIT_PASSES):
        camera = placed(distance)
        pixels, _, inside = camera.project(path.positions)
        if not bool(np.asarray(inside, dtype=bool).all()):
            # Nothing better is available: the sphere fit contains the path, so this is the loop declining to fix a
            # frame it cannot see the whole of rather than a camera that draws half a trial.
            return camera
        covered_u = float(pixels[:, 0].max() - pixels[:, 0].min())
        covered_v = float(pixels[:, 1].max() - pixels[:, 1].min())
        needed = max(covered_u / (_FIT_FILL * int(width)), covered_v / (_FIT_FILL * int(height)))
        if not math.isfinite(needed) or needed <= 0.0 or abs(needed - 1.0) <= 1e-3:
            return camera
        distance = distance * needed
    return placed(distance)


def path_numbers(path: ToolPath, *, fps: float | None = None) -> dict[str, object]:
    """Returns a path as the numbers a picture of it cannot be checked against.

    Everything here is a distance in metres or a rate in metres per second, and every one of them is computed from the
    recorded states rather than from the drawing: a picture a reader cannot check is a picture a reader has to trust.

    Args:
        path: The path.
        fps: The recording's control rate [Hz], used for the speed and the duration when the path carries no timeline
            of its own. ``None`` with no times leaves both out rather than guessing a rate.

    Returns:
        The numbers: ``points``, ``length_m``, ``straight_line_m``, ``extent_m`` (per world axis), ``start_m``,
        ``end_m``, and — when a rate is known — ``duration_s``, ``mean_speed_m_s`` and ``peak_speed_m_s``.
    """
    positions = path.positions
    steps = np.linalg.norm(np.diff(positions, axis=0), axis=1) if path.count > 1 else np.zeros(0)
    length = float(steps.sum())
    numbers: dict[str, object] = {
        "points": path.count,
        "length_m": length,
        "straight_line_m": float(np.linalg.norm(positions[-1] - positions[0])),
        "extent_m": {axis: float(value) for axis, value in zip(("x", "y", "z"), path.extent(), strict=True)},
        "start_m": [float(value) for value in positions[0]],
        "end_m": [float(value) for value in positions[-1]],
    }
    times = path.times
    if times is None and fps is not None and path.count > 1:
        times = np.arange(path.count, dtype=float) / float(fps)
    if times is not None and path.count > 1:
        gaps = np.diff(times)
        duration = float(times[-1] - times[0])
        numbers["duration_s"] = duration
        if duration > 0.0:
            numbers["mean_speed_m_s"] = length / duration
        moving = gaps > 0.0
        if bool(moving.any()):
            numbers["peak_speed_m_s"] = float((steps[moving] / gaps[moving]).max())
    return numbers
