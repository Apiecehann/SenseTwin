"""The ink a trial's tool path is drawn with: colours, strokes, ticks, the inset and the origin triad.

The half of :mod:`visualization.track` that touches the paper. Everything here draws through a
:class:`~visualization.software.Camera` the path half framed, so it imports that half and never the other way round.
"""

from __future__ import annotations

import math

import numpy as np
from PIL import Image, ImageDraw

from sensetwin.learning.visualization.software import BACKGROUND, MAX_PANEL_SPAN, Camera
from sensetwin.learning.visualization.track_path import ToolPath, _MIN_RADIUS_M, plan_camera


PATH_START_RGB: tuple[int, int, int] = (94, 219, 130)
"""Colour of the path's first step, a bright green [-]. See :data:`PATH_END_RGB`."""

PATH_END_RGB: tuple[int, int, int] = (255, 90, 60)
"""Colour of the path's last step, a hot red [-].

Two named endpoints rather than a dependency's colour map, for the reason the module states: a path's colour is its
*time*, so the picture has to say which end is which without a legend, and green-to-red is the one convention a reader
of a trajectory already has. Both ends are bright enough to read against :data:`~visualization.software.BACKGROUND`,
and the ramp is in the two colours' own coordinates — the drawing truncates, as the rest of this module's pictures do.
"""

TICK_RGB: tuple[int, int, int] = (222, 222, 222)
"""Colour of an orientation tick [-]. Muted white, so the ticks read as annotation beside the coloured path."""

OUTLINE_RGB: tuple[int, int, int] = (14, 16, 18)
"""Colour every stroke is drawn over, two pixels wider than the stroke itself [-].

**An overlay is read on top of a photograph, and a photograph is every colour.** The scene these paths are drawn on is a
light grey table under a white cup with a black arm across it, so a green line reads on the table and disappears on the
cup, and a red one does the opposite. A dark outline under the colour is what makes the track visible wherever it goes,
and it is the standard answer for the same reason on a map: the line is two strokes, not one, and the outer one is a
constant that no scene can match.

It is invisible on :data:`~visualization.software.BACKGROUND`, which is deliberate — the plan and perspective views are
drawn on the background alone, and there the outline costs nothing.
"""

INSET_BORDER_RGB: tuple[int, int, int] = (120, 124, 132)
"""Frame around the inset a still carries (§13) [-], so the small plan view reads as a panel and not as part of the
frame it is pasted on."""

MIN_INSET_SIDE: int = 16
"""Smallest inset worth drawing [px]. Below this a plan view is a dot and a border, and a caller with a panel this small
is one whose frames carry no room for a second picture."""

TRIAD_RGB: dict[str, tuple[int, int, int]] = {
    "x": (255, 80, 80),
    "y": (80, 220, 120),
    "z": (90, 150, 255),
}
"""The world origin's three axes [-], by axis name. Red, green and blue for x, y and z — the convention every
coordinate frame in this stack is drawn by, so a reader has learned it before they see this picture."""

ORIGIN_TRIAD_M: float = 0.05
"""How long the world origin's axes are drawn [m].

A fixed length in metres rather than a fraction of the path, because it is the one thing in the picture that is a
**scale reference**: a 50 mm triad beside a 300 mm path says how big the path is, and a triad that grew with the path
would say nothing. Every picture that draws it states the length in its caption.
"""


def _ramp_colour(index: int, count: int) -> tuple[int, int, int]:
    """Returns the colour of one of ``count`` steps, from :data:`PATH_START_RGB` to :data:`PATH_END_RGB`.

    Args:
        index: Which step [-].
        count: How many steps the path has [-].

    Returns:
        The colour, ``(r, g, b)`` in ``0-255``.
    """
    along = 0.0 if count <= 1 else index / (count - 1)
    return tuple(  # type: ignore[return-value]
        int(round(start + (end - start) * along))
        for start, end in zip(PATH_START_RGB, PATH_END_RGB, strict=True)
    )


def _drawable(camera: Camera, depths: np.ndarray, inside: np.ndarray) -> np.ndarray:
    """Returns which projected points a segment may use, as a ``(n,)`` mask of bool.

    A point a lens has no pixel for is not a point: behind a pinhole, past the angle a fisheye is modelled for, or on a
    radial map's branch point behind the camera. Everything a segment needs is here, so the segment test and the tick
    test cannot disagree about which points exist.

    Args:
        camera: The camera the points were projected through.
        depths: ``(n,)`` depths [m].
        inside: ``(n,)`` whether the lens has a pixel for the point.

    Returns:
        The mask.
    """
    drawable = np.asarray(inside, dtype=bool).copy()
    if camera.lens is not None and camera.lens.divides_by_depth:
        drawable &= depths > 1e-3
    return drawable


def _segment_is_drawable(camera: Camera, first: np.ndarray, second: np.ndarray) -> bool:
    """Returns whether a segment between two projected pixels may be stroked.

    The one extra test a segment has over a point is the discontinuity guard: on the lens modes whose rays converge from
    far behind the camera, a segment with its two ends on either side of the wrap projects across the whole picture, and
    stroking it draws a line the tool never travelled.

    Args:
        camera: The camera the pixels were projected through.
        first: ``(2,)`` pixel coordinate of one end.
        second: ``(2,)`` pixel coordinate of the other.

    Returns:
        Whether to draw it.
    """
    if camera.lens is None or not camera.lens.sorts_by_distance:
        return True
    span = np.abs(np.asarray(first, float) - np.asarray(second, float))
    return bool(span[0] <= camera.width * MAX_PANEL_SPAN and span[1] <= camera.height * MAX_PANEL_SPAN)


def _on_screen_extent(pixels: np.ndarray, drawable: np.ndarray, width: int, height: int) -> float:
    """Returns the longest side of the box the path occupies **on the paper** [px].

    This is the measure the stroke width is capped by: how big the drawing is, not how long its line is. The two differ
    when a path doubles back — a grasp descends, wiggles and lifts, so the drawn line is three times its own box — and
    the box is the one that matches what a person sees: a squiggle inside a hundred pixels is a squiggle however many
    times it doubles back, and a stroke measured by the line's length leaves it as thick as a path that fills the frame.

    Two things are left out, and both matter. A point a lens has no pixel for is not on the paper at all (behind a
    pinhole, past the angle a fisheye is modelled for), and a point whose pixel is outside the image *rectangle* has a
    pixel that means nothing: a ``Camera`` reports the lens' own domain and not the frame's edge, so a trail around a
    wrist camera reaches pixel coordinates in the tens of thousands and would set the stroke by how far away a point
    that is not in the picture happens to be.

    Fewer than two points on the paper is no extent at all, which the caller reads as the floor.

    Args:
        pixels: ``(n, 2)`` projected pixel coordinates.
        drawable: ``(n,)`` which of them the lens has a pixel for.
        width: Image width [px].
        height: Image height [px].

    Returns:
        The longest of the two spans [px], or ``0.0`` for fewer than two points on the paper.
    """
    projected = np.asarray(pixels, dtype=float)
    shown = np.asarray(drawable, dtype=bool).copy()
    shown &= (projected[:, 0] >= 0.0) & (projected[:, 0] < float(width))
    shown &= (projected[:, 1] >= 0.0) & (projected[:, 1] < float(height))
    on_paper = projected[shown]
    if len(on_paper) < 2:
        return 0.0
    return float(max(on_paper[:, 0].max() - on_paper[:, 0].min(), on_paper[:, 1].max() - on_paper[:, 1].min()))


def _stroke(draw: ImageDraw.ImageDraw, points: list, colour: tuple[int, int, int], width: int, *, outline: bool) -> None:
    """Draws one line as a colour over a two-pixel-wider outline; see :data:`OUTLINE_RGB`.

    Args:
        draw: The image's drawing context.
        points: The endpoints, as ``(u, v)`` pairs.
        colour: The line's own colour, ``(r, g, b)``.
        width: The line's own width [px].
        outline: Whether to draw the outline under it.
    """
    if outline:
        draw.line(points, fill=OUTLINE_RGB, width=width + 2, joint="curve")
    draw.line(points, fill=colour, width=width, joint="curve")


def _stamp(
    draw: ImageDraw.ImageDraw, centre: np.ndarray, colour: tuple[int, int, int], radius: int, *, outline: bool
) -> None:
    """Fills a dot at one projected point, with the same outline every stroke carries.

    Args:
        draw: The image's drawing context.
        centre: ``(2,)`` pixel coordinate of the dot's centre.
        colour: The dot's colour, ``(r, g, b)``.
        radius: The dot's radius [px].
        outline: Whether to draw the outline around it.
    """
    box = [centre[0] - radius, centre[1] - radius, centre[0] + radius, centre[1] + radius]
    if outline:
        draw.ellipse([box[0] - 2, box[1] - 2, box[2] + 2, box[3] + 2], fill=OUTLINE_RGB)
    draw.ellipse(box, fill=colour)


def stroke_width(height: int, *, extent_px: float | None = None) -> int:
    """Returns the line width a track is drawn at on a panel of a given height, and on a path of a given size [px].

    The width is a fraction of the panel rather than a constant, because these pictures are drawn at more than one size
    and a line that reads at one is a hairline at another. At a ninetieth of the height it is 3 px on a 270-px frame and
    6 px on a 540-px one, and the marker at each end is twice that.

    **And it is capped by how big the path is on the paper**, which is the correction that matters more. A trail that
    sweeps across its frame reads as a line at the panel's width; the *same* width on a trail that fits in a hundred
    pixels is a blob with a dot at each end, and that is what a camera fixed in the world draws — measured on the
    shipped task, a four-environment collect at 2.5 m spacing, the scene view renders 0.8 m of motion inside a **102-px**
    box of its 960x540 panel while the wrist view's own trail occupies **108 px** of it. A fortieth of that box is eight
    pixels of stroke on a 320-px path and two on an 80-px one, which reads as a line at both; the cap keeps a path that
    fills the panel at the panel's own width, and a picture whose path is off it entirely at the floor rather than at
    nothing.

    Args:
        height: The panel's height [px].
        extent_px: The longest on-screen side of the path on this panel [px] (:func:`_on_screen_extent`), or ``None``
            for the panel's width alone — which is what the world views, whose path fills the frame, are drawn at.

    Returns:
        The line width [px], at least two.
    """
    panel = max(2, int(round(int(height) / 90.0)))
    if extent_px is None:
        return panel
    return max(2, min(panel, int(round(float(extent_px) / 40.0))))


def draw_path(
    image: Image.Image,
    camera: Camera,
    path: ToolPath,
    *,
    ticks: int = 12,
    tick_fraction: float = 0.06,
    line_width: int | None = None,
    dot: int | None = None,
    outline: bool = True,
) -> int:
    """Draws a path onto an image through a camera, and returns how many segments were drawn.

    The return is not decoration: a path can legitimately draw nothing — a lens the whole path is behind, a trail whose
    one point is off the frame — and a caller that reports "four pictures written" without it is a caller that cannot
    tell a picture of a path from a picture of nothing.

    Every stroke is drawn over a dark outline (:data:`OUTLINE_RGB`), because this picture's usual background is a
    *photograph*: without the outline the line is drawn and invisible wherever the scene happens to be its own colour.

    Args:
        image: The image to draw on, modified in place.
        camera: The camera to project through. Its lens is used as given, so a path drawn on a recorded frame goes
            through the *recording's* lens and not the one the camera's own entry states.
        path: The path to draw.
        ticks: How many orientation ticks to spread over the path [-]. ``0`` draws none.
        tick_fraction: Tick length as a fraction of the path's own bounding-box diagonal [-].
        line_width: Width of the path's own lines [px], or ``None`` for :func:`stroke_width` of this camera's height.
        dot: Radius of the dot at each end [px], or ``None`` for twice the line width. ``0`` draws none.
        outline: Whether every stroke is drawn over the dark outline. ``False`` is for a caller comparing ink.

    Returns:
        How many of the path's segments were drawn.

    Raises:
        ValueError: If the image's size is not the camera's, which would draw every pixel at a scale the projection did
            not use.
    """
    if (image.width, image.height) != (camera.width, camera.height):
        raise ValueError(
            f"the image is {image.width}x{image.height} px and the camera projects onto "
            f"{camera.width}x{camera.height} px; a path drawn at the wrong size is a path in the wrong pixel"
        )
    draw = ImageDraw.Draw(image)
    pixels, depths, inside = camera.project(path.positions)
    drawable = _drawable(camera, depths, inside)
    width = (
        int(line_width)
        if line_width is not None
        else stroke_width(
            camera.height, extent_px=_on_screen_extent(pixels, drawable, camera.width, camera.height)
        )
    )
    radius = 2 * width if dot is None else int(dot)
    drawn = 0
    for index in range(path.count - 1):
        if not (drawable[index] and drawable[index + 1]):
            continue
        if not _segment_is_drawable(camera, pixels[index], pixels[index + 1]):
            continue
        _stroke(
            draw,
            [tuple(pixels[index]), tuple(pixels[index + 1])],
            _ramp_colour(index, path.count),
            width,
            outline=outline,
        )
        drawn += 1

    length = float(tick_fraction) * max(path.diagonal(), _MIN_RADIUS_M)
    if ticks > 0 and path.axes is not None and length > 0.0:
        every = max(1, int(math.ceil(path.count / float(ticks))))
        for index in range(0, path.count, every):
            ends = np.stack([path.positions[index], path.positions[index] + path.axes[index] * length])
            tick_pixels, tick_depths, tick_inside = camera.project(ends)
            if not _drawable(camera, tick_depths, tick_inside).all():
                continue
            if not _segment_is_drawable(camera, tick_pixels[0], tick_pixels[1]):
                continue
            _stroke(draw, [tuple(tick_pixels[0]), tuple(tick_pixels[1])], TICK_RGB, max(1, width - 1), outline=outline)

    if radius > 0:
        ends = [(0, PATH_START_RGB)] if path.count == 1 else [(0, PATH_START_RGB), (path.count - 1, PATH_END_RGB)]
        for index, colour in ends:
            if not drawable[index]:
                continue
            centre = pixels[index]
            _stamp(draw, centre, colour, radius, outline=outline)
    return drawn


def draw_inset(
    image: Image.Image,
    path: ToolPath,
    *,
    fit: ToolPath | None = None,
    scale: float = 0.35,
    margin: float = 0.15,
    corner: str = "top-right",
    border: int = 8,
    ticks: int = 0,
) -> int:
    """Draws a small plan view of a path into one corner of a picture, and returns its segment count.

    **Why a still carries one.** A path drawn on a camera's own frame is only visible if that camera happened to be
    looking at it: the world-fixed scene camera sees a 0.8 m motion as about 20 px at 480x270, and the wrist camera looks
    down the very axis the tool travels, so at the row a point belongs to that point is behind the lens
    (:data:`OUTLINE_RGB`, §13). The inset is the part of the picture that does not depend on the camera at all: a plan
    view of the *whole* trial, in the corner, with the trail growing in it — so a person watching a video always has the
    motion somewhere on the screen.

    **The inset is fitted once and not per frame.** `fit` is the path the small camera is framed on — the whole trial —
    while `path` is what is drawn in it, which is the trail so far. Fitting each frame to its own trail would rescale the
    inset as it grew and make a straight line look like a wobble.

    Args:
        image: The image to draw into, modified in place.
        path: The path to draw inside the inset — usually the trail up to this frame.
        fit: The path the inset is framed on; ``None`` frames it on ``path`` itself.
        scale: Side of the inset as a fraction of the picture's *shorter* side [-].
        margin: Fraction of the fitted path's extent to leave as border inside the inset [-].
        corner: Which corner to paste it into: ``"top-left"``, ``"top-right"``, ``"bottom-left"`` or
            ``"bottom-right"``.
        border: Gap between the inset and the picture's edge [px].
        ticks: Orientation ticks to draw inside it [-]. ``0`` is the default: at this size they are noise.

    Returns:
        How many of the drawn path's segments were drawn in the inset.

    Raises:
        ValueError: If the corner is not one of the four, or the picture is too small to hold the inset and its border.
    """
    if corner not in ("top-left", "top-right", "bottom-left", "bottom-right"):
        raise ValueError(f"corner is one of the four corners and {corner!r} is not one of them")
    side = max(MIN_INSET_SIDE, int(round(float(scale) * min(image.width, image.height))))
    if side + 2 * int(border) > min(image.width, image.height):
        raise ValueError(
            f"an inset of {side} px with a {border} px border does not fit in a {image.width}x{image.height} px "
            f"picture; lower the inset scale. A caller drawing a picture this small is one whose frames have no room "
            f"for a second one, and it should ask for no inset rather than for half of one"
        )
    camera = plan_camera(fit if fit is not None else path, width=side, height=side, margin=margin)
    panel = Image.new("RGB", (side, side), BACKGROUND)
    drawn = draw_path(panel, camera, path, ticks=ticks)
    panel_draw = ImageDraw.Draw(panel)
    panel_draw.rectangle([0, 0, side - 1, side - 1], outline=INSET_BORDER_RGB, width=1)
    panel_draw.text((4, 4), "plan", fill=(235, 235, 235))
    left = int(border) if "left" in corner else image.width - side - int(border)
    top = int(border) if "top" in corner else image.height - side - int(border)
    image.paste(panel, (left, top))
    return drawn


def draw_origin(image: Image.Image, camera: Camera, *, length: float = ORIGIN_TRIAD_M) -> bool:
    """Draws the world origin's three axes, and returns whether it was drawn at all.

    A path's own shape says nothing about where in the room it happened, and the recording holds no furniture to draw
    beside it (§12). The triad is the one fixed reference that is true of every recording, and its length in metres is
    the picture's scale: at :data:`ORIGIN_TRIAD_M` it is short enough to sit beside a grasp and is stated in the caption.
    A plan view draws the ``z`` axis as a single point, because the ``z`` axis *is* that view's view direction — the
    triad is a coordinate frame and not three lines of equal length on the paper.

    Args:
        image: The image to draw on, modified in place.
        camera: The camera to project through.
        length: How long each axis is drawn [m].

    Returns:
        Whether the origin and all three tips had pixels; ``False`` leaves the image untouched, because half a triad is
        a wrong coordinate frame rather than a partial one.
    """
    if (image.width, image.height) != (camera.width, camera.height):
        raise ValueError(
            f"the image is {image.width}x{image.height} px and the camera projects onto "
            f"{camera.width}x{camera.height} px; an origin drawn at the wrong size is an origin in the wrong pixel"
        )
    ends = np.array([[0.0, 0.0, 0.0], [length, 0.0, 0.0], [0.0, length, 0.0], [0.0, 0.0, length]])
    pixels, depths, inside = camera.project(ends)
    if not _drawable(camera, depths, inside).all():
        return False
    draw = ImageDraw.Draw(image)
    for axis, index in zip(("x", "y", "z"), (1, 2, 3), strict=True):
        if not _segment_is_drawable(camera, pixels[0], pixels[index]):
            return False
        _stroke(draw, [tuple(pixels[0]), tuple(pixels[index])], TRIAD_RGB[axis], max(1, stroke_width(camera.height) - 1), outline=True)
    return True


def annotate(image: Image.Image, lines: list[str]) -> None:
    """Draws text lines in the image's top-left corner, in the style the state-drawn panel writes its captions in.

    Args:
        image: The image to draw on, modified in place.
        lines: The lines, top to bottom.
    """
    draw = ImageDraw.Draw(image)
    for row, text in enumerate(lines):
        draw.text((10, 10 + 14 * row), text, fill=(235, 235, 235))
