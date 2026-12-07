"""A software renderer for the simulation *state*.

**Why this exists next to a camera rather than instead of one.** The camera tier renders: every declared view draws
its own rays through Newton's Warp tracer (`docs/sensors_and_calibration.md`), and a run records what its cameras saw, which
this module turns into a video or a re-projection (``docs/architecture.md``). What a tracer cannot show is the
*physics* — it draws the visual meshes, and a grasp is decided by the
collision geometry and by which jaw carries the force. So this draws the state instead, which for diagnosing a grasp is
the better instrument: it draws the **collision** geometry the physics actually uses rather than the visual meshes, and
it can annotate what matters — which jaw carries force, whether the palm is loaded, where the cup is. A photorealistic
frame shows you a cup; this shows you a cup 40 mm inside a table. It also needs no renderer, no camera sensor and no
scene prims, so it draws a run that was recorded before any camera existed.

**And it draws the camera's own lens, from state rather than from rays.** A camera here projects through a
:class:`~sensetwin.sensors.lens.LensModel`, so all eight of the tier's projection modes and both distortion models come
out of it: a fisheye, an equirectangular panorama, a cylindrical one, an orthographic scene view, a pinhole with a
calibration's coefficients. Where the ray tracer is *given* a ray grid — a run's frames are a lens' own rays, whatever
the projection (:mod:`sensetwin.sensors.rays`) — this one walks the geometry and projects each vertex, so it needs no
renderer, no GPU and no scene, and it draws the collision meshes a ray tracer would need a BVH for. Both go through the
same lens object, so a mode cannot mean one thing here and another in a recording.

The renderer is deliberately small: a lens, back-face culling, painter's-algorithm depth sorting (no z-buffer — the
scenes here are a handful of convex parts), flat Lambert shading, and PIL polygon fills. Every input is a pose plus a
mesh, so it is a pure function of state and testable without a simulator.

**Three things a polygon rasteriser needs that a lens does not provide.** A long thin triangle whose vertices project
to wildly different places is a *seam* problem: on a panorama, a triangle that straddles the wrap-around projects to two
pixels a whole image apart, and filling it would smear a streak across the frame — such a triangle is dropped rather
than drawn through the seam. A triangle with a vertex outside the lens' domain is dropped, because its pixels do not
mean anything. And the sort key is the depth the lens reports, which is the forward distance for the modes that look
along the axis and the distance from the eye for the wide ones, where the forward distance is not monotone along a ray.

The camera record it draws *through* — where it is, which way it looks, the lens and the optical-frame conversion — is
`software_camera.py`'s, because that record is a contract rather than part of the paint.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np
from PIL import Image, ImageDraw

from sensetwin.sensors.vision.lens import MODE_ORTHOGRAPHIC, LensModel
from sensetwin.learning.visualization.software_camera import DEFAULT_FOCAL_PX, Camera, _normalise

__all__ = [
    "BACKGROUND",
    "MAX_PANEL_SPAN",
    "Camera",
    "Mesh",
    "Scene",
    "grid",
    "render_frame",
    "shade",
    "side_by_side",
]

BACKGROUND: tuple[int, int, int] = (28, 30, 34)
"""Frame background, a dark grey [-]. Chosen so a white cup and a black robot both read against it."""

LIGHT: tuple[float, float, float] = (-0.4, -0.7, 0.6)
"""Direction the light comes *from*, normalised internally [-]. Roughly over the viewer's left shoulder."""



MAX_EDGE: float = 0.02
"""Longest triangle edge the painter's sort is allowed to reason about [m].

A painter's algorithm assigns one depth to a whole triangle, so that depth has to stand for every pixel the triangle
covers. It cannot when a single triangle spans a 1.2 m tabletop: its mean vertex depth is dragged towards its nearest
corner — measured at **1.87 m** for the table's near top triangle, against **1.96 m** for a cup standing *on* that
table — so the table wins the sort and paints the cup's lower **18 pixel rows** (43 mm of a 92.5 mm cup) away. The
rendered result is a cup that looks half sunk into the table, which was reported as exactly that and cost a round.

Subdividing until every edge is below this length bounds the error by the size of a triangle instead of the size of a
face: at 20 mm the same frame draws the cup's full silhouette.
"""

MAX_PANEL_SPAN: float = 0.25
"""The largest fraction of a panel one triangle may cover in a wide-angle frame [-].

Four of the lens' eight modes are not injective over the sphere. A panorama's longitude wraps at 180 degrees, and every
radial mode's azimuth is undefined on the optical axis *behind* the camera — where an equidistant fisheye's radius is
``pi f``, a quarter of a picture away from where that ray's neighbours land. A triangle with a vertex on each side of
such a discontinuity projects to a polygon that has nothing to do with the surface it came from: filled, it is a streak
across the frame or a wash over the whole disc, and both read as a rendering fault rather than as geometry.

The guard is a bound on how much of a panel a single triangle may cover, and the bound is measured rather than picked:
at :data:`MAX_EDGE` a 20 mm triangle covers ``20 * f / d`` pixels, which in the frames these modes are used for — a
100-200 px focal length on a 480-px panel — is 20-40 px at the 99 mm the wrist camera looks at, against a threshold of
120. The pinhole and orthographic modes carry no such guard: their maps are injective, so a triangle always projects to
the triangle of its own vertices, which is asserted by ``tests/visualization/test_software.py``.
"""


@dataclass(slots=True)
class Mesh:
    """A triangle mesh in a body's local frame.

    Attributes:
        points: ``(n, 3)`` vertices [m].
        faces: ``(m, 3)`` vertex indices.
        colour: Base RGB in ``0-255``.
        subdivisions: Cache of :meth:`subdivided`, keyed by the edge limit. Not part of the mesh's identity.
    """

    points: np.ndarray
    faces: np.ndarray
    colour: tuple[int, int, int]
    subdivisions: dict[float, tuple[np.ndarray, np.ndarray]] = field(default_factory=dict, repr=False)

    def subdivided(self, max_edge: float = MAX_EDGE) -> tuple[np.ndarray, np.ndarray]:
        """Returns ``(points, faces)`` with every triangle's edges shorter than ``max_edge``, computed once.

        The result is geometrically identical — the same surface, cut finer — so this is safe for any mesh, and it is
        what makes a centroid-depth sort usable on the scene's large flat faces. See :data:`MAX_EDGE`.

        Args:
            max_edge: Longest edge to leave in place [m].

        Returns:
            The subdivided ``(points, faces)``.
        """
        key = float(max_edge)
        cached = self.subdivisions.get(key)
        if cached is None:
            cached = subdivide(self.points, self.faces, key)
            self.subdivisions[key] = cached
        return cached


def subdivide(
    points: np.ndarray, faces: np.ndarray, max_edge: float
) -> tuple[np.ndarray, np.ndarray]:
    """Splits triangles along their longest edge until no edge exceeds ``max_edge``.

    A long thin triangle is split repeatedly at midpoints, which is enough here: the surfaces that matter are flat
    faces and gently curved hulls, and each split halves the offending edge, so the depth a triangle claims shrinks
    with it.

    Args:
        points: ``(n, 3)`` vertices [m].
        faces: ``(m, 3)`` triangles.
        max_edge: Longest edge to leave in place [m].

    Returns:
        ``(points, faces)`` for the finer surface, with the added midpoints appended to the vertex list.
    """
    if faces.size == 0 or max_edge <= 0.0:
        return points, faces
    limit = float(max_edge) ** 2
    vertices = [np.asarray(point, dtype=float) for point in points]
    out: list[tuple[int, int, int]] = []
    stack: list[tuple[int, int, int]] = [tuple(int(index) for index in face) for face in faces]
    while stack:
        a, b, c = stack.pop()
        squared = (
            float(((vertices[a] - vertices[b]) ** 2).sum()),
            float(((vertices[b] - vertices[c]) ** 2).sum()),
            float(((vertices[c] - vertices[a]) ** 2).sum()),
        )
        longest = max(squared)
        if longest <= limit:
            out.append((a, b, c))
            continue
        if longest == squared[0]:
            mid = _midpoint(vertices, a, b)
            stack.append((a, mid, c))
            stack.append((mid, b, c))
        elif longest == squared[1]:
            mid = _midpoint(vertices, b, c)
            stack.append((a, b, mid))
            stack.append((a, mid, c))
        else:
            mid = _midpoint(vertices, c, a)
            stack.append((a, b, mid))
            stack.append((mid, b, c))
    return np.asarray(vertices, dtype=float), np.asarray(out, dtype=np.int64)


def _midpoint(vertices: list[np.ndarray], first: int, second: int) -> int:
    """Appends the midpoint of two vertices and returns its index.

    Args:
        vertices: The vertex list, extended in place.
        first: Index of one endpoint.
        second: Index of the other endpoint.

    Returns:
        The midpoint's index.
    """
    vertices.append(0.5 * (vertices[first] + vertices[second]))
    return len(vertices) - 1


@dataclass(slots=True)
class Placed:
    """A mesh placed in the world.

    Attributes:
        mesh: The mesh.
        position: World position of the body's frame [m].
        rotation: ``(3, 3)`` rotation from the body frame to the world.
        label: Optional label drawn at the body's origin.
    """

    mesh: Mesh
    position: np.ndarray
    rotation: np.ndarray
    label: str | None = None


@dataclass(slots=True)
class Scene:
    """Everything to draw in one frame.

    Attributes:
        placed: The placed meshes.
        camera: The camera.
        lines: Extra world-space line segments, as ``(start, end, colour)``, for things with no geometry of their own.
        annotations: Text lines drawn in the corner, outside the 3-D projection.
    """

    placed: list[Placed] = field(default_factory=list)
    camera: Camera = Camera(eye=(1.7, -1.5, 1.05), lookat=(0.55, 0.0, 0.06))
    lines: list[tuple[np.ndarray, np.ndarray, tuple[int, int, int]]] = field(default_factory=list)
    annotations: list[str] = field(default_factory=list)


def shade(normals: np.ndarray, colour: tuple[int, int, int], *, ambient: float = 0.35) -> np.ndarray:
    """Flat Lambert shading for a batch of triangles.

    Args:
        normals: ``(m, 3)`` unit face normals in the world.
        colour: Base RGB in ``0-255``.
        ambient: Fraction of the base colour kept regardless of orientation [-].

    Returns:
        ``(m, 3)`` uint8 RGB values.
    """
    light = _normalise(np.array(LIGHT, float))
    lambert = np.clip(normals @ light, 0.0, 1.0)
    intensity = ambient + (1.0 - ambient) * lambert
    return np.clip(np.outer(intensity, np.array(colour, float)), 0, 255).astype(np.uint8)


def render_frame(scene: Scene) -> Image.Image:
    """Renders one frame through the camera's lens.

    Triangles are transformed to the world, back-face culled, projected, and painted back-to-front. There is no
    z-buffer: sorting by centroid depth is enough *once every triangle is small compared with the scene* — which is why
    each mesh is subdivided to :data:`MAX_EDGE` first. Without that, the table's 1.2 m top triangle claims a depth
    nearer than the cup standing on it and paints the cup's lower half away; see :data:`MAX_EDGE` for the measurement.

    Three tests decide whether a triangle is drawn, and each is a property of the *lens* rather than of this function:
    the back-face test, which is a ray from the eye for every mode whose rays converge and the constant view direction
    for the orthographic one, where they do not; the domain test, which drops a triangle with a vertex the projection
    has no pixel for; and the near-plane test, which only means anything for the mode that divides by a distance. A
    further test drops a triangle that straddles a panorama's seam, where its vertices project a whole image apart and
    filling it would smear a streak across the frame.

    Args:
        scene: What to draw.

    Returns:
        The rendered image.
    """
    camera = scene.camera
    lens = camera.lens
    image = Image.new("RGB", (camera.width, camera.height), BACKGROUND)
    draw = ImageDraw.Draw(image)
    view_direction = camera.axes()[0]

    triangles: list[tuple[float, np.ndarray, np.ndarray]] = []
    for placed in scene.placed:
        rotation = np.asarray(placed.rotation, float)
        points, faces = placed.mesh.subdivided(MAX_EDGE)
        world = points @ rotation.T + np.asarray(placed.position, float)
        if faces.size == 0:
            continue
        corners = world[faces]  # (m, 3, 3)
        normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
        lengths = np.linalg.norm(normals, axis=1, keepdims=True)
        normals = normals / np.where(lengths < 1e-12, 1.0, lengths)
        pixels, depths, inside = camera.project(world)
        face_depth = depths[faces].mean(axis=1)
        # Back-face culling: keep triangles whose normal faces the camera. Parallel rays have one direction for every
        # face, so the orthographic mode asks the normal against it; every other mode's rays converge on the eye.
        if lens.mode == MODE_ORTHOGRAPHIC:
            to_camera = np.tile(-view_direction, (len(corners), 1))
        else:
            to_camera = np.array(camera.eye, float) - corners.mean(axis=1)
        front = np.einsum("ij,ij->i", normals, to_camera) > 0.0
        # A triangle is drawable when every vertex has a pixel. Clipping a triangle that straddles the edge of the
        # lens' domain needs a real clipper; dropping it is honest for this scene, where the camera sits inside it.
        visible = inside[faces].all(axis=1)
        if lens.divides_by_depth:
            visible &= (depths[faces] > 1e-3).all(axis=1)
        keep = np.where(front & visible)[0]
        if keep.size == 0:
            continue
        if lens.sorts_by_distance:
            # The discontinuity guard: a triangle whose vertices land on both sides of a wrap is dropped rather than
            # filled across the frame. See `MAX_PANEL_SPAN` for the measurement behind the threshold.
            corners_px = pixels[faces[keep]]
            spans = corners_px.max(axis=1) - corners_px.min(axis=1)
            keep = keep[(spans[:, 0] <= camera.width * MAX_PANEL_SPAN) & (spans[:, 1] <= camera.height * MAX_PANEL_SPAN)]
            if keep.size == 0:
                continue
        colours = shade(normals[keep], placed.mesh.colour)
        for row, index in enumerate(keep):
            triangles.append((float(face_depth[index]), pixels[faces[index]], colours[row]))

    triangles.sort(key=lambda item: -item[0])  # far to near
    for _, polygon, colour in triangles:
        draw.polygon([tuple(point) for point in polygon], fill=tuple(int(v) for v in colour))

    for start, end, colour in scene.lines:
        ends = np.stack([start, end])
        pixels, depths, inside = camera.project(ends)
        drawable = bool(inside.all()) and (not lens.divides_by_depth or bool((depths > 1e-3).all()))
        if drawable and lens.sorts_by_distance:
            span = np.abs(pixels[0] - pixels[1])
            drawable = bool(span[0] <= camera.width * MAX_PANEL_SPAN and span[1] <= camera.height * MAX_PANEL_SPAN)
        if drawable:
            draw.line([tuple(pixels[0]), tuple(pixels[1])], fill=colour, width=2)

    for row, text in enumerate(scene.annotations):
        draw.text((10, 10 + 14 * row), text, fill=(235, 235, 235))
    return image


def side_by_side(panels: Sequence[Image.Image], *, gap: int = 4) -> Image.Image:
    """Returns the panels laid out left to right, with a dark seam between them.

    Two views of one instant are worth more side by side than one after the other: the full view says *where the arm
    is* and the wrist view says *what the jaws are doing*, and a viewer comparing them across a cut has to hold one in
    memory while the other plays. The seam is what makes it a comparison rather than a very wide picture — without it
    the eye reads the join as scene geometry.

    Args:
        panels: The panels, in the order they are to appear; the first lands leftmost.
        gap: Width of the seam between panels [px]. ``0`` puts them flush.

    Returns:
        The composite, at the height of the tallest panel.

    Raises:
        ValueError: If no panel was given, or the gap is negative.
    """
    if not panels:
        raise ValueError("side_by_side needs at least one panel")
    if gap < 0:
        raise ValueError(f"gap must not be negative, got {gap}")
    height = max(panel.height for panel in panels)
    width = sum(panel.width for panel in panels) + gap * (len(panels) - 1)
    composite = Image.new("RGB", (width, height), BACKGROUND)
    left = 0
    for panel in panels:
        # Centred vertically rather than stretched: a panel that is not as tall as the composite is a different sensor
        # size and not a different aspect ratio, and stretching it would move every pixel off its projection.
        composite.paste(panel, (left, (height - panel.height) // 2))
        left += panel.width + gap
    return composite


def grid(
    panels: Sequence[Image.Image],
    *,
    columns: int | None = None,
    gap: int = 4,
    fill: tuple[int, int, int] = BACKGROUND,
) -> Image.Image:
    """Returns the panels laid out in a grid, with the same seam :func:`side_by_side` uses.

    One row is the right picture for two views and an unreadable one for six: a six-view recording laid out flat is
    either six panels wide — a strip nobody can see at once — or six stacked, which is not a comparison. This is the
    layout for the rest of them, and it is the *same* seam and the same centring, so two views of one size come out of
    either function as one picture (`docs/architecture.md`).

    Cells are sized by the largest panel rather than by each panel's own size, because a grid's rows have to line up
    to be a grid; a smaller panel is centred in its cell and the slack is the background. A cell nothing was handed is
    left as the background rather than filled with a copy of a neighbour: a grid of five views in a 2x3 layout has one
    empty corner, and a picture that repeats a camera to fill it is a picture that lies about which camera saw what.

    Args:
        panels: The panels, in the order they are to appear; the first lands in the top-left cell, and they fill
            row by row.
        columns: Panels per row [-], or ``None`` for ``ceil(sqrt(n))`` — the squarest grid, which is what a set of
            equal tiles wants whatever their number.
        gap: Width of the seam between cells [px]. ``0`` puts them flush.
        fill: The colour of the seam and of an unfilled cell, as ``(r, g, b)``.

    Returns:
        The composite.

    Raises:
        ValueError: If no panel was given, the gap is negative, or ``columns`` is given and is less than one.
    """
    if not panels:
        raise ValueError("grid needs at least one panel")
    if gap < 0:
        raise ValueError(f"gap must not be negative, got {gap}")
    if columns is None:
        across = int(math.ceil(math.sqrt(len(panels))))
    else:
        across = int(columns)
        if across < 1:
            raise ValueError(f"columns must be at least one, got {columns}")
    down = -(-len(panels) // across)  # ceil: the last row may be short
    cell_width = max(panel.width for panel in panels)
    cell_height = max(panel.height for panel in panels)
    composite = Image.new(
        "RGB",
        (across * cell_width + gap * (across - 1), down * cell_height + gap * (down - 1)),
        fill,
    )
    for index, panel in enumerate(panels):
        row, column = divmod(index, across)
        # Centred in its cell, for the reason `side_by_side` centres vertically: the slack is a different panel size
        # and not a different projection, so the panel is pasted where it belongs rather than stretched to fit.
        composite.paste(
            panel,
            (
                column * (cell_width + gap) + (cell_width - panel.width) // 2,
                row * (cell_height + gap) + (cell_height - panel.height) // 2,
            ),
        )
    return composite
