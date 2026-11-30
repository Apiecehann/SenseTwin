"""A trial's tool path: the numbers, the two framings, and what actually reaches the paper.

Everything here is arrays and a `Camera`, so the whole module is checked without a recording, a simulator or a GPU —
which is what makes it trustworthy as the picture a person reads a run by. The measurements are of the things a reader
would notice and could not check by eye: that the plan view is at a scale in metres, that the margin is the one asked
for, that the perspective view frames the whole path and does not leave it a quarter of the frame, that the drawing
paints its own two ends in their own colours, and that a segment crossing a lens' discontinuity is dropped rather than
stroked across the picture (`docs/07-visualization` §12).
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from PIL import Image

from hardware.sensors.lens import (
    MODE_ORTHOGRAPHIC,
    MODE_PANORAMIC,
    MODE_PERSPECTIVE,
    LensModel,
)
from visualization.software import BACKGROUND, Camera
from visualization.track import (
    INSET_BORDER_RGB,
    ORIGIN_TRIAD_M,
    OUTLINE_RGB,
    PATH_END_RGB,
    PATH_START_RGB,
    TRIAD_RGB,
    ToolPath,
    _on_screen_extent,
    draw_inset,
    draw_origin,
    draw_path,
    path_numbers,
    perspective_camera,
    plan_camera,
    stroke_width,
)

STAIRS = np.array([[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.1, 0.2, 0.0], [0.1, 0.2, -0.3]])


def _empty(width: int, height: int) -> Image.Image:
    """Returns a blank picture of one size, which is what every draw test starts from."""
    return Image.new("RGB", (width, height), BACKGROUND)


def _pixel(image: Image.Image, point: np.ndarray) -> tuple[int, int, int]:
    """Returns the colour of the pixel a projected point lands on, rounded the way PIL fills it."""
    return tuple(np.asarray(image)[int(round(point[1])), int(round(point[0]))])


def test_a_path_is_a_shape_and_a_finiteness_it_can_be_drawn_from() -> None:
    """Every way a path can be wrong is refused where it is built, because a picture of it would not look wrong."""
    with pytest.raises(ValueError, match=r"\(T, 3\)"):
        ToolPath(positions=np.zeros((4, 2)))
    with pytest.raises(ValueError, match=r"\(T, 3\)"):
        ToolPath(positions=np.zeros(3))
    with pytest.raises(ValueError, match="at least one point"):
        ToolPath(positions=np.zeros((0, 3)))
    with pytest.raises(ValueError, match="non-finite"):
        ToolPath(positions=np.array([[0.0, 0.0, 0.0], [np.nan, 0.0, 0.0]]))
    with pytest.raises(ValueError, match="axes"):
        ToolPath(positions=np.zeros((4, 3)), axes=np.zeros((3, 3)))
    with pytest.raises(ValueError, match="steps"):
        ToolPath(positions=np.zeros((4, 3)), steps=np.zeros((4, 2)))
    with pytest.raises(ValueError, match="times"):
        ToolPath(positions=np.zeros((4, 3)), times=np.zeros((1, 4)))

    # A column and a flat vector are one statement, and both are taken: a caller that sliced a channel keeps it.
    path = ToolPath(positions=np.zeros((2, 3)), steps=np.zeros((2, 1)), times=np.zeros(2))
    assert path.steps is not None and path.steps.shape == (2,)
    assert path.count == 2


def test_a_path_counts_its_own_length_and_its_own_speed() -> None:
    """The numbers a picture cannot be checked against, each of them in metres or metres per second."""
    path = ToolPath(positions=STAIRS, times=np.arange(4) / 10.0)
    numbers = path_numbers(path)

    assert numbers["points"] == 4
    assert numbers["length_m"] == pytest.approx(0.6)
    assert numbers["straight_line_m"] == pytest.approx(float(np.linalg.norm([0.1, 0.2, -0.3])))
    assert numbers["start_m"] == [0.0, 0.0, 0.0]
    assert numbers["end_m"] == [0.1, 0.2, -0.3]
    extent = numbers["extent_m"]
    assert isinstance(extent, dict)
    assert (extent["x"], extent["y"], extent["z"]) == (pytest.approx(0.1), pytest.approx(0.2), pytest.approx(0.3))
    assert numbers["duration_s"] == pytest.approx(0.3)
    assert numbers["mean_speed_m_s"] == pytest.approx(2.0)
    # Three steps of 0.1, 0.2 and 0.3 m at a tenth of a second each: the peak is the last one and not the mean.
    assert numbers["peak_speed_m_s"] == pytest.approx(3.0)

    # A rate is only used when the path has no clock of its own, and a path with neither has no speed to state.
    assert path_numbers(ToolPath(positions=STAIRS), fps=10.0)["peak_speed_m_s"] == pytest.approx(3.0)
    assert "peak_speed_m_s" not in path_numbers(ToolPath(positions=STAIRS))
    assert "duration_s" not in path_numbers(ToolPath(positions=np.array([[0.0, 0.0, 0.0]])))


def test_a_trail_is_its_own_prefix_and_never_nothing() -> None:
    """A still at one step draws the trail up to it, clamped so a still is never a picture of an empty path."""
    path = ToolPath(positions=STAIRS, axes=np.tile([0.0, 0.0, 1.0], (4, 1)))
    assert path.upto(2).count == 2
    assert path.upto(0).count == 1
    assert path.upto(99).count == 4
    assert path.upto(2).positions.tolist() == STAIRS[:2].tolist()
    assert path.upto(2).axes is not None and path.upto(2).axes.shape == (2, 3)


def test_the_plan_view_is_a_drawing_at_a_scale_in_metres() -> None:
    """A hundred millimetres of world is a fixed number of pixels, which is what makes a plan view measurable."""
    path = ToolPath(positions=np.array([[0.5, 0.0, 0.1], [0.6, 0.0, 0.1]]))
    camera = plan_camera(path, width=200, height=200, margin=0.0)
    pixels, depths, inside = camera.project(path.positions)

    assert camera.lens is not None and camera.lens.mode == MODE_ORTHOGRAPHIC
    assert inside.all(), "an orthographic lens has no domain to be outside of"
    assert camera.axes()[0] == pytest.approx([0.0, 0.0, -1.0]), "the plan view looks straight down the world's -z"
    assert depths[0] == pytest.approx(depths[1]), "a level path is one depth: nothing here divides by it"
    # The box is 0.1 m across in x and nothing in y, so the width binds: 200 px over 0.1 m is 2000 px per metre.
    assert camera.lens.focal_px == pytest.approx(2000.0)
    assert pixels[1][0] - pixels[0][0] == pytest.approx(200.0)
    assert pixels[0][1] == pytest.approx(pixels[1][1]), "+y is up the picture, so a step along +x does not move v"
    assert pixels[0][0] == pytest.approx(0.0), "with no margin the path starts at the edge it was fitted to"


@pytest.mark.parametrize("margin", [0.0, 0.15, 0.5])
def test_the_plan_view_leaves_the_margin_the_caller_asked_for(margin: float) -> None:
    """The border is the caller's number, measured on the axis that binds, and the path is inside the frame."""
    path = ToolPath(positions=np.array([[0.0, 0.0, 0.0], [0.2, 0.1, 0.05]]))
    camera = plan_camera(path, width=320, height=240, margin=margin)
    pixels, _, _ = camera.project(path.positions)
    covered = pixels[:, 0].max() - pixels[:, 0].min()
    assert covered == pytest.approx(320.0 / (1.0 + margin)), "x binds at this aspect ratio, so x carries the margin"
    assert 0.0 <= pixels[:, 0].min() and pixels[:, 0].max() <= 320.0
    assert 0.0 <= pixels[:, 1].min() and pixels[:, 1].max() <= 240.0

    # A path that never moved still gets a legible scale rather than a division by zero: the module's own floor on the
    # world extent a plan view covers is 20 mm, and the aspect ratio decides which axis carries it.
    still = plan_camera(ToolPath(positions=np.zeros((3, 3))), width=320, height=240)
    assert still.lens is not None and min(still.lens.orthographic_extent_m) == pytest.approx(0.02)


def test_the_perspective_view_frames_the_path_and_fills_the_frame() -> None:
    """Every point has a pixel, and the fit is tight: a safe sphere fit alone leaves the path a quarter of the frame."""
    rng = np.random.default_rng(0)
    positions = rng.normal(size=(60, 3)) * np.array([0.30, 0.05, 0.02]) + np.array([0.5, 0.0, 0.1])
    path = ToolPath(positions=positions)
    camera = perspective_camera(path, width=480, height=270)
    pixels, depths, inside = camera.project(path.positions)

    assert camera.lens is not None and camera.lens.mode == MODE_PERSPECTIVE
    assert inside.all(), "the bounding sphere is a safe fit, so nothing may land outside the lens"
    assert float(depths.min()) > 0.0
    covered = (
        (pixels[:, 0].max() - pixels[:, 0].min()) / 480.0,
        (pixels[:, 1].max() - pixels[:, 1].min()) / 270.0,
    )
    assert max(covered) == pytest.approx(0.9, abs=0.02), "the binding axis fills the frame the loop was told to fill"
    assert min(covered) <= 0.9 + 1e-6, "an axis cannot be over-filled: the path would be clipped"

    # The azimuth and the elevation are the caller's, and two of them are two viewpoints of one path.
    other = perspective_camera(path, width=480, height=270, azimuth_deg=52.0, elevation_deg=10.0)
    assert other.eye != camera.eye
    seen, _, seen_inside = other.project(path.positions)
    assert seen_inside.all()
    assert not np.allclose(seen, pixels)


def test_drawing_a_path_paints_its_own_two_ends_in_their_own_colours() -> None:
    """The ramp says which end is which without a legend, and nothing is painted off the path."""
    path = ToolPath(
        positions=np.array([[0.5, 0.0, 0.1], [0.55, 0.03, 0.1], [0.6, 0.0, 0.1]]),
        axes=np.tile([0.0, 0.0, 1.0], (3, 1)),
    )
    camera = plan_camera(path, width=200, height=150)
    pixels, _, _ = camera.project(path.positions)

    plain = _empty(200, 150)
    assert draw_path(plain, camera, path, ticks=0) == 2, "three points are two segments and both are drawable"
    assert _pixel(plain, pixels[0]) == PATH_START_RGB, "the first point is not the ramp's own start colour"
    assert _pixel(plain, pixels[2]) == PATH_END_RGB, "the last point is not the ramp's own end colour"
    assert _pixel(plain, np.array([2.0, 2.0])) == BACKGROUND, "something was painted away from the path"

    # A tick is drawn along the tool's own axis from the point it belongs to, so it is more ink beside the same path.
    ticked = _empty(200, 150)
    draw_path(ticked, camera, path, ticks=3, tick_fraction=0.1)
    assert int((np.asarray(plain) != np.asarray(ticked)).any(axis=2).sum()) > 0
    assert _pixel(ticked, np.array([2.0, 2.0])) == BACKGROUND, "a tick was painted away from the path it belongs to"

    # A one-point path is a dot at its own start colour, and it is not a segment.
    single = ToolPath(positions=np.array([[0.5, 0.0, 0.1]]))
    one = _empty(200, 150)
    assert draw_path(one, plan_camera(single, width=200, height=150), single) == 0
    start_marks = (np.asarray(one) == np.array(PATH_START_RGB, dtype=np.uint8)).all(axis=2)
    assert int(start_marks.sum()) > 0, "a one-point path was not drawn as a dot"


def test_a_path_the_lens_has_no_pixel_for_draws_nothing() -> None:
    """Behind a pinhole there is no picture, and the honest output of the drawing is zero rather than a line."""
    path = ToolPath(positions=np.array([[0.0, 0.0, -1.0], [0.0, 0.0, -2.0]]))
    camera = Camera(eye=(0.0, 0.0, 0.0), lookat=(0.0, 0.0, 1.0), width=100, height=100)
    image = _empty(100, 100)
    assert draw_path(image, camera, path) == 0
    assert np.array_equal(np.asarray(image), np.full((100, 100, 3), BACKGROUND, dtype=np.uint8))


def test_a_segment_across_a_panorama_wrap_is_dropped_rather_than_stroked_across_the_frame() -> None:
    """Two points a whole turn apart are a segment that crossed the discontinuity, and filling it smears the picture."""
    lens = LensModel(mode=MODE_PANORAMIC, focal_length=1.0, horizontal_aperture=2.0 * math.pi, width=180, height=90)
    camera = Camera(eye=(0.0, 0.0, 0.0), lookat=(0.0, 0.0, 1.0), up=(0.0, 1.0, 0.0), width=180, height=90, lens=lens)
    path = ToolPath(positions=np.array([[0.0, 0.0, -1.0], [0.0, 0.0, 1.0]]))
    pixels, _, inside = camera.project(path.positions)
    assert inside.all(), "both points are inside a half turn of the axis; the wrap is in the *segment*"
    assert abs(pixels[1][0] - pixels[0][0]) > camera.width * 0.25

    image = _empty(180, 90)
    assert draw_path(image, camera, path, dot=0) == 0
    assert np.array_equal(np.asarray(image), np.full((90, 180, 3), BACKGROUND, dtype=np.uint8))
    # The two points still have pixels, so their dots are drawn: it is the *segment* the wrap made meaningless, and a
    # dot at each end is what says where the two ends are without a line through the middle of the picture.
    marked = _empty(180, 90)
    assert draw_path(marked, camera, path) == 0
    assert not np.array_equal(np.asarray(marked), np.asarray(image))


def test_the_origin_is_drawn_only_when_the_whole_triad_has_a_pixel() -> None:
    """Half a coordinate frame is a wrong one, so the triad is all three axes or nothing at all."""
    path = ToolPath(positions=np.array([[0.0, 0.0, 0.0], [0.05, 0.02, 0.0]]))
    camera = plan_camera(path, width=200, height=150)
    image = _empty(200, 150)
    assert draw_origin(image, camera) is True
    tips, _, _ = camera.project(
        np.array([[ORIGIN_TRIAD_M, 0.0, 0.0], [0.0, ORIGIN_TRIAD_M, 0.0], [0.0, 0.0, ORIGIN_TRIAD_M]])
    )
    painted = np.asarray(image)
    for axis, tip in zip(("x", "y", "z"), tips, strict=True):
        colour = np.array(TRIAD_RGB[axis], dtype=np.uint8)
        marks = np.argwhere((painted == colour).all(axis=2))
        assert marks.size, f"the origin's {axis} axis was not drawn in its own colour"
        # Each axis is drawn from the origin outwards, so its ink reaches the tip it was asked for.
        assert float(np.abs(marks[:, 1] - tip[0]).min()) <= 2.0

    # A camera that cannot see the origin leaves the picture exactly as it was, rather than drawing one axis of three.
    away = Camera(eye=(5.0, 5.0, 5.0), lookat=(9.0, 9.0, 9.0), width=200, height=150)
    untouched = _empty(200, 150)
    assert draw_origin(untouched, away) is False
    assert np.array_equal(np.asarray(untouched), np.full((150, 200, 3), BACKGROUND, dtype=np.uint8))


def test_every_stroke_is_drawn_over_a_dark_outline_so_a_light_scene_cannot_swallow_it() -> None:
    """The line is two strokes and not one: on a white table a green path is drawn and invisible without the outline."""
    path = ToolPath(positions=np.array([[0.5, 0.0, 0.1], [0.6, 0.05, 0.1]]))
    camera = plan_camera(path, width=120, height=90)
    white = Image.new("RGB", (120, 90), (255, 255, 255))

    assert draw_path(white, camera, path, ticks=0) == 1
    pixels = np.asarray(white)
    assert (pixels == np.array(PATH_START_RGB, dtype=np.uint8)).all(axis=2).any(), "the path itself was not drawn"
    assert (pixels == np.array(OUTLINE_RGB, dtype=np.uint8)).all(axis=2).any(), "no outline was drawn under it"

    plain = Image.new("RGB", (120, 90), (255, 255, 255))
    draw_path(plain, camera, path, ticks=0, outline=False)
    bare = np.asarray(plain)
    assert not (bare == np.array(OUTLINE_RGB, dtype=np.uint8)).all(axis=2).any()
    # The outline is the wider of the two strokes, so without it there is less ink: the difference is the halo.
    drawn = (pixels != np.array((255, 255, 255), dtype=np.uint8)).any(axis=2).sum()
    assert int(drawn) > int((bare != np.array((255, 255, 255), dtype=np.uint8)).any(axis=2).sum())


def test_the_stroke_is_a_fraction_of_the_panel_and_never_a_hairline() -> None:
    """A width that reads on a 540-px panel is a hairline on a 270-px one, so it is stated per panel."""
    assert stroke_width(270) == 3
    assert stroke_width(540) == 6
    assert stroke_width(540) / 540 == pytest.approx(stroke_width(270) / 270)
    assert stroke_width(40) == 2, "the floor: a line thinner than two pixels is not a line a person sees"

    # And the default really is that width: a line along the world's +x is horizontal on the plan view, so the rows it
    # covers are its thickness and nothing else.
    path = ToolPath(positions=np.array([[0.5, 0.0, 0.1], [0.62, 0.0, 0.1]]))
    for height in (90, 180):
        camera = plan_camera(path, width=2 * height, height=height)
        image = _empty(2 * height, height)
        draw_path(image, camera, path, ticks=0, dot=0, outline=False)
        rows = np.nonzero((np.asarray(image) != np.array(BACKGROUND, dtype=np.uint8)).any(axis=2))[0]
        assert int(rows.max() - rows.min()) + 1 == stroke_width(height)


def test_an_inset_puts_the_whole_path_in_the_corner_it_is_asked_for() -> None:
    """The one part of a still that does not depend on where the camera was pointing (`docs/07-visualization` §13)."""
    path = ToolPath(positions=np.linspace([0.4, -0.1, 0.05], [0.7, 0.15, 0.3], 40))
    half = path.upto(20)

    for corner, (left, top) in (
        ("top-left", (True, True)),
        ("top-right", (False, True)),
        ("bottom-left", (True, False)),
        ("bottom-right", (False, False)),
    ):
        image = _empty(200, 150)
        assert draw_inset(image, half, fit=path, scale=0.4, corner=corner) == 19
        changed = np.argwhere((np.asarray(image) != np.array(BACKGROUND, dtype=np.uint8)).any(axis=2))
        middle_x, middle_y = image.width / 2, image.height / 2
        assert (changed[:, 1] < middle_x).all() == left, f"{corner} is not on the left/right it names"
        assert (changed[:, 0] < middle_y).all() == top, f"{corner} is not on the top/bottom it names"
        # The border is what makes the small picture read as a panel rather than as part of the frame.
        assert (np.asarray(image) == np.array(INSET_BORDER_RGB, dtype=np.uint8)).all(axis=2).any()

    # The inset grows with the trail inside a picture that does not move, because it is framed on `fit` and not on what
    # is drawn in it: two trails of one trial land in the same box.
    grown_a, grown_b = _empty(200, 150), _empty(200, 150)
    draw_inset(grown_a, path.upto(10), fit=path, scale=0.4)
    draw_inset(grown_b, half, fit=path, scale=0.4)
    assert not np.array_equal(np.asarray(grown_a), np.asarray(grown_b)), "the inset did not grow with the trail"
    box_a = np.argwhere((np.asarray(grown_a) != np.array(BACKGROUND, dtype=np.uint8)).any(axis=2))
    box_b = np.argwhere((np.asarray(grown_b) != np.array(BACKGROUND, dtype=np.uint8)).any(axis=2))
    assert box_a[:, 1].min() == box_b[:, 1].min() and box_a[:, 0].min() == box_b[:, 0].min(), (
        "the inset moved: it is framed on the trail and not on the whole path"
    )

    with pytest.raises(ValueError, match="corner"):
        draw_inset(_empty(200, 150), half, corner="middle")
    with pytest.raises(ValueError, match="does not fit"):
        draw_inset(_empty(20, 20), half, scale=1.0)


def test_a_path_that_is_short_on_the_paper_is_drawn_thin_and_not_at_the_panels_width() -> None:
    """A camera fixed in the world draws 0.8 m of motion inside a hundred pixels, and a panel-wide stroke there is a blob.

    Measured, and it is the correction that matters more than the width rule itself: the scene view of the shipped task
    renders a trial inside a **102-px** box of a 960x540 panel, where a 6-px stroke with a 12-px dot at each end is a
    blob; the wrist view's own trail occupies 108 px of the same panel and is drawn the same way.
    """
    long_path = ToolPath(positions=np.linspace([0.2, 0.0, 0.0], [0.8, 0.0, 0.0], 20))
    camera = plan_camera(long_path, width=960, height=540)
    short = ToolPath(positions=np.array([[0.5, 0.0, 0.1], [0.52, 0.0, 0.1]]))
    pixels, depths, inside = camera.project(short.positions)
    extent = _on_screen_extent(pixels, inside & (depths > 0.0), 960, 540)
    assert extent < 60.0, "this test needs a trail that is short on the paper"

    assert stroke_width(540) == 6, "the panel's own width"
    assert stroke_width(540, extent_px=400) == 6, "a path that fills the panel keeps it"
    assert stroke_width(540, extent_px=extent) == 2, "a trail this short is drawn at the floor"

    image = _empty(960, 540)
    draw_path(image, camera, short, ticks=0, dot=0, outline=False)
    rows = np.nonzero((np.asarray(image) != np.array(BACKGROUND, dtype=np.uint8)).any(axis=2))[0]
    assert int(rows.max() - rows.min()) + 1 == 2, "the stroke on a short trail is the floor, not the panel's width"

    # The same camera and the same panel, for a path that *does* fill the frame: the cap is a cap and not a change of
    # rule, and the stroke there is still the panel's own width.
    filled = _empty(960, 540)
    draw_path(filled, camera, long_path, ticks=0, dot=0, outline=False)
    rows = np.nonzero((np.asarray(filled) != np.array(BACKGROUND, dtype=np.uint8)).any(axis=2))[0]
    assert int(rows.max() - rows.min()) + 1 == 6


def test_the_extent_is_measured_on_the_paper_and_not_at_the_lens_own_domain() -> None:
    """A point behind a lens, or outside the frame, is not on the paper and must not set the stroke.

    A ``Camera`` reports the *lens'* domain and not the image's edge, and a trail around a wrist camera reaches pixel
    coordinates in the tens of thousands: measuring those would set the stroke by how far away a point that is not in
    the picture happens to be.
    """
    inside = np.array([[10.0, 10.0], [110.0, 10.0], [110.0, 60.0]])
    shown = np.ones(3, dtype=bool)
    assert _on_screen_extent(inside, shown, 960, 540) == pytest.approx(100.0)

    # The same three points plus two that are off the paper, one behind the lens: the box does not move.
    stretched = np.vstack([inside, [[5000.0, 5000.0], [-3000.0, 12.0]]])
    still_shown = np.array([True, True, True, True, False])
    assert _on_screen_extent(stretched, still_shown, 960, 540) == pytest.approx(100.0)
    # And it does not move even when the lens reports a pixel for every one of them, which is exactly what a wrist
    # camera does for a point far outside its frame: the clip to the paper is what protects the measure, not the mask.
    assert _on_screen_extent(stretched, np.ones(5, dtype=bool), 960, 540) == pytest.approx(100.0)

    # Nothing on the paper is no extent at all, which the caller reads as the floor.
    assert _on_screen_extent(np.array([[5000.0, 5000.0]]), np.array([True]), 960, 540) == 0.0


def test_a_picture_at_the_wrong_size_is_refused_rather_than_drawn() -> None:
    """A path drawn at a size the projection did not use is a path in the wrong pixel, and it looks plausible."""
    path = ToolPath(positions=STAIRS)
    camera = plan_camera(path, width=200, height=150)
    with pytest.raises(ValueError, match="wrong size"):
        draw_path(_empty(100, 150), camera, path)
    with pytest.raises(ValueError, match="wrong size"):
        draw_origin(_empty(200, 100), camera)
