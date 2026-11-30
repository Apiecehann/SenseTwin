"""The software renderer: projection, culling, shading and painting.

No simulator here, and that is the point of the module being written as pure functions of *state*: a camera and a
handful of meshes are enough to test the whole thing, which is what makes it trustworthy as the instrument that shows
what a run did. It is the renderer that needs no camera sensor, so it also draws a state-only task — the camera tier's
own frames are `newton_warp`'s and are checked by `tests/integration/test_camera_render.py`.

**And it is the only renderer here that draws the camera's own lens.** The ray tracer behind every run is a pinhole
through the image centre, so the fisheye, panoramic, cylindrical and orthographic frames this file renders exist
nowhere else on this box — which makes these the tests that a projection mode is real rather than configuration. Every
one of them is measured in pixels of a rendered frame: an object *behind* the camera that a pinhole cannot draw and a
180-degree fisheye can, a triangle that would smear across a panorama's seam and is dropped instead, and a barrel
distortion that pulls an off-axis object towards the centre of the frame.

One frame is this file's subject; what happens to *several* of them — `side_by_side` and `grid`, the sheet a video is
written in — is `test_software_layout.py`'s.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from hardware.sensors.lens import (
    MODE_CYLINDRICAL,
    MODE_FISHEYE_EQUIDISTANT,
    MODE_FISHEYE_EQUISOLID,
    MODE_FISHEYE_ORTHOGRAPHIC,
    MODE_FISHEYE_STEREOGRAPHIC,
    MODE_ORTHOGRAPHIC,
    MODE_PANORAMIC,
    MODE_PERSPECTIVE,
    PROJECTION_MODES,
    Distortion,
    LensModel,
)
from visualization.software import BACKGROUND, Camera, Mesh, Placed, Scene, render_frame, shade

IDENTITY = np.eye(3)
REPO_ROOT = Path(__file__).resolve().parents[2]


def _wrist_lens() -> LensModel:
    """Returns the shipped wrist camera's lens, read from the sheet that states the measured mount.

    The tier carries no camera, so the measured numbers live in ``examples/configs/move-cup.yml`` and nowhere else; this
    is the one home read through the config file, so the state-drawn frame and the recorded one are the same projection.
    """
    from tasks.config_file import load_task_config

    mounts = load_task_config(REPO_ROOT / "examples" / "configs" / "move-cup.yml").sensors.resolved_mounts()
    return next(mount for mount in mounts if mount.name == "wrist").lens


def test_the_camera_projects_a_point_on_the_view_axis_to_the_image_centre():
    """The forward direction must land on the middle of the frame, or every joint of the projection is suspect."""
    camera = Camera(eye=(0.0, 0.0, 0.0), lookat=(1.0, 0.0, 0.0), width=200, height=100)
    pixels, depth, inside = camera.project(np.array([[5.0, 0.0, 0.0]]))
    assert depth[0] == pytest.approx(5.0)
    assert inside.all()
    assert pixels[0][0] == pytest.approx(100.0)
    assert pixels[0][1] == pytest.approx(50.0)


def test_projection_scales_with_distance():
    """Twice as far is half the offset from the centre — the definition of a perspective projection."""
    camera = Camera(eye=(0.0, 0.0, 0.0), lookat=(1.0, 0.0, 0.0), width=200, height=100, focal=100.0)
    near, _, _ = camera.project(np.array([[2.0, 1.0, 0.0]]))
    far, _, _ = camera.project(np.array([[4.0, 1.0, 0.0]]))
    assert near[0][0] - 100.0 == pytest.approx(-50.0)  # +y is left, so it moves left of centre
    assert far[0][0] - 100.0 == pytest.approx(-25.0)


def test_a_point_behind_the_camera_has_non_positive_depth():
    camera = Camera(eye=(0.0, 0.0, 0.0), lookat=(1.0, 0.0, 0.0))
    _, depth, inside = camera.project(np.array([[-3.0, 0.0, 0.0]]))
    assert depth[0] < 0.0, "callers discard these, so the sign has to be right"
    assert not bool(inside[0]), "and the lens says so, rather than the caller having to know the sign convention"


def test_a_camera_is_the_mount_it_is_built_from_through_that_mounts_own_lens():
    """The bridge between a mount and a frame: the same picture, whether the lens is given or its focal length is.

    ``tools/render_video.py`` draws each panel through the mount's lens at the panel's resolution, and the older form of
    the same camera was a literal focal length in pixels. Both are the same projection, which is the claim that lets a
    recording's frames and a state-drawn video be compared at all — and the axes conversion is where they could differ:
    the lens projects in an optical frame and this camera's own axes are the ROS ones, so a sign error there would draw
    a mirrored scene.
    """
    point = np.array([[0.12, -0.05, 0.03]])
    lens = _wrist_lens()
    through_lens = Camera(eye=(0.0, 0.0, 0.0), lookat=(1.0, 0.0, 0.0), width=480, height=270, lens=lens)
    through_focal = Camera(eye=(0.0, 0.0, 0.0), lookat=(1.0, 0.0, 0.0), width=480, height=270, focal=lens.focal_px)
    assert through_lens.project(point)[0] == pytest.approx(through_focal.project(point)[0])
    assert through_lens.lens.horizontal_fov_deg == pytest.approx(73.7398, abs=1e-4)

    with pytest.raises(ValueError, match="one lens"):
        Camera(eye=(0.0, 0.0, 0.0), lookat=(1.0, 0.0, 0.0), lens=lens, focal=320.0)


def test_a_camera_looking_straight_down_is_not_degenerate():
    """`lookat - eye` parallel to `up` leaves no unique basis; the camera has to pick one rather than divide by zero."""
    camera = Camera(eye=(0.0, 0.0, 2.0), lookat=(0.0, 0.0, 0.0), up=(0.0, 0.0, 1.0))
    x_axis, y_axis, z_axis = camera.axes()
    for axis in (x_axis, y_axis, z_axis):
        assert np.isfinite(axis).all()
        assert float(np.linalg.norm(axis)) == pytest.approx(1.0)
    assert float(np.dot(x_axis, z_axis)) == pytest.approx(0.0)


def test_shading_follows_the_light_and_keeps_an_ambient_floor():
    """A face pointing at the light is brighter than one facing away, and neither goes black."""
    towards = shade(np.array([[0.0, 0.0, 1.0]]), (200, 200, 200))
    away = shade(np.array([[0.0, 0.0, -1.0]]), (200, 200, 200))
    assert towards[0].mean() > away[0].mean()
    assert away[0].min() > 0, "an unlit face should still show its shape, not vanish"


def test_a_cube_in_front_of_the_camera_is_drawn_and_the_background_is_not():
    """The end-to-end path: a mesh becomes coloured pixels, and the frame is not left blank."""
    cube = Mesh(
        points=np.array([[x, y, z] for x in (-0.5, 0.5) for y in (-0.5, 0.5) for z in (-0.5, 0.5)]),
        faces=np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1],
                        [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]]),
        colour=(255, 0, 0),
    )
    scene = Scene(
        placed=[Placed(cube, np.array([0.0, 0.0, 0.0]), IDENTITY)],
        camera=Camera(eye=(2.0, 0.0, 0.0), lookat=(0.0, 0.0, 0.0), width=120, height=120, focal=120.0),
    )
    image = render_frame(scene)
    array = np.asarray(image)
    assert array.shape == (120, 120, 3)
    background = np.all(np.abs(array.astype(int) - BACKGROUND) <= 6, axis=2)
    drawn = ~background
    assert drawn.mean() > 0.1, "the cube should cover a good part of a close-up frame"
    # Red-dominant pixels: the base colour survives shading.
    assert (array[..., 0][drawn].mean() > array[..., 1][drawn].mean() + 40), "the cube is not red"


def test_a_mesh_behind_the_camera_is_culled_rather_than_wrapped_around_the_frame():
    """A triangle with a vertex behind the camera cannot be projected without a clipper; it must be dropped.

    Dropping it is the honest choice for this scene — the camera sits outside everything — and the failure mode it
    avoids is a polygon that wraps across the whole image, which would look like a rendering bug and not one.
    """
    triangle = Mesh(
        points=np.array([[3.0, -0.5, 0.0], [3.0, 0.5, 0.0], [-3.0, 0.0, 0.0]]),
        faces=np.array([[0, 1, 2]]),
        colour=(0, 255, 0),
    )
    scene = Scene(
        placed=[Placed(triangle, np.zeros(3), IDENTITY)],
        camera=Camera(eye=(0.0, 0.0, 0.0), lookat=(1.0, 0.0, 0.0), width=80, height=80),
    )
    assert np.all(np.asarray(render_frame(scene)) == np.asarray(render_frame(Scene(camera=scene.camera))))


def test_nearer_geometry_is_painted_over_farther_geometry():
    """Painter's algorithm: the depth sort has to put the near quad last.

    The quads are in the ``y-z`` plane at fixed ``x``, so they *face* a camera looking along ``+x``. A quad in the
    ``x-y`` plane would be edge-on to that camera and project to a sliver, which is how the first version of this test
    managed to assert nothing at all was drawn.
    """
    quad = Mesh(
        points=np.array([[0.0, -0.3, -0.3], [0.0, 0.3, -0.3], [0.0, 0.3, 0.3], [0.0, -0.3, 0.3]]),
        faces=np.array([[0, 2, 1], [0, 3, 2]]),  # wound so the normal points back at the camera
        colour=(255, 0, 0),
    )
    near = Mesh(quad.points.copy(), quad.faces.copy(), (0, 0, 255))
    scene = Scene(
        placed=[Placed(quad, np.array([3.0, 0.0, 0.0]), IDENTITY),
                Placed(near, np.array([1.5, 0.0, 0.0]), IDENTITY)],
        camera=Camera(eye=(0.0, 0.0, 0.0), lookat=(1.0, 0.0, 0.0), width=60, height=60, focal=60.0),
    )
    array = np.asarray(render_frame(scene)).reshape(-1, 3)
    blue = array[:, 2].astype(int) > array[:, 0].astype(int) + 30
    red = array[:, 0].astype(int) > array[:, 2].astype(int) + 30
    assert blue.any(), "nothing blue was drawn"
    assert not red.any(), "the far red plate was painted over the near blue one"


def test_annotations_are_drawn_over_the_scene():
    """The overlay is the diagnostic half of the frame: forces and phase are what make it worth watching."""
    camera = Camera(eye=(2.0, 0.0, 0.0), lookat=(0.0, 0.0, 0.0), width=320, height=120)
    plain = np.asarray(render_frame(Scene(camera=camera)))
    annotated = np.asarray(render_frame(Scene(camera=camera, annotations=["jaw forces 12.3 4.5 N", "phase close"])))
    assert annotated.shape == plain.shape
    assert not np.array_equal(annotated, plain), "the annotation changed nothing"
    bright = (annotated > 200).all(axis=2)
    assert bright.sum() > 20, "expected bright text pixels"


def _box(size: tuple[float, float, float], colour: tuple[int, int, int]) -> Mesh:
    """Returns a triangulated axis-aligned box centred on the origin."""
    half = np.array(size, float) / 2.0
    corners = np.array(
        [[sx * half[0], sy * half[1], sz * half[2]] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]
    )
    faces = np.array([
        [0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1],
        [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3],
    ])
    return Mesh(corners, faces, colour)


def _red_pixels(image) -> tuple[int, int]:
    """Returns ``(count, lowest row)`` of the red object in a frame, or ``(0, -1)``."""
    array = np.asarray(image).astype(int)
    mask = array[:, :, 0] > 2 * array[:, :, 1] + 30
    rows = np.nonzero(mask.any(axis=1))[0]
    return int(mask.sum()), int(rows.max()) if rows.size else -1


def _red_centroid(image) -> tuple[float, float]:
    """Returns the centroid of a frame's red pixels [px], which is where an object was drawn."""
    array = np.asarray(image).astype(int)
    mask = array[:, :, 0] > 2 * array[:, :, 1] + 30
    rows, columns = np.nonzero(mask)
    return (float(columns.mean()), float(rows.mean()))


def test_a_small_object_standing_on_a_large_slab_keeps_its_whole_silhouette():
    """The occlusion bug that was read as "the cup is stuck in the ground".

    A painter's algorithm gives one depth to a whole triangle, and a triangle spanning this slab claims the depth of its
    *nearest corner*. Measured on the real scene, the table's near top triangle claimed **1.87 m** against the cup's
    **1.96 m**, won the sort, and painted the cup's lower **18 pixel rows** — 43 mm of a 92.5 mm cup — away. The picture
    showed a cup sunk into the table, and that is what a viewer reported; the simulator's cup was on the table the whole
    time.

    The object here is deliberately small and deliberately sits *on* the slab, because that is the configuration that
    fails: a 40 mm box near the middle of a 1.2 m slab, with the two renders compared pixel for pixel.
    """
    slab = _box((1.2, 0.8, 0.05), (128, 128, 128))
    box = _box((0.04, 0.04, 0.04), (255, 0, 0))
    camera = Camera(eye=(1.62, -1.34, 1.02), lookat=(0.56, 0.0, 0.05), width=480, height=270, focal=432.0)
    place_box = Placed(box, np.array([0.6, 0.0, 0.02]), IDENTITY)
    place_slab = Placed(slab, np.array([0.5, 0.0, -0.025]), IDENTITY)

    alone = _red_pixels(render_frame(Scene(placed=[place_box], camera=camera)))
    with_slab = _red_pixels(render_frame(Scene(placed=[place_slab, place_box], camera=camera)))
    assert alone[0] > 100, "the box was not drawn at all, so this test would assert nothing"
    assert with_slab[0] >= 0.9 * alone[0], (
        f"the slab painted over the box: {with_slab[0]} of {alone[0]} pixels survived"
    )
    assert abs(with_slab[1] - alone[1]) <= 3, (
        f"the box's lowest drawn row moved from {alone[1]} to {with_slab[1]} — its base was painted away"
    )


def _red_mask(image) -> np.ndarray:
    """Returns the boolean mask of a frame's red pixels."""
    array = np.asarray(image).astype(int)
    return array[:, :, 0] > 2 * array[:, :, 1] + 30


def _red_radii(image, centre: tuple[float, float]) -> np.ndarray:
    """Returns how far each of a frame's red pixels is from a point [px]."""
    rows, columns = np.nonzero(_red_mask(image))
    return np.hypot(columns - centre[0], rows - centre[1])


@pytest.mark.parametrize("mode", [MODE_FISHEYE_EQUIDISTANT, MODE_FISHEYE_EQUISOLID])
def test_a_wide_lens_draws_what_is_behind_the_camera_and_a_pinhole_cannot(mode: str) -> None:
    """The assertion that a projection mode is real: a marker on the axis *behind* the camera.

    ``r = f theta`` sends a half turn to ``pi f`` pixels, so an equidistant fisheye draws what a pinhole has no pixel
    for at all — and where it draws it is the claim, not that it drew something: the marker is on the optical axis, and
    an equidistant fisheye puts it at a radius of **94 px** on a 240-px panel, an equisolid one at **60 px** (``2 f``).
    The instrument is the range of radii of the red pixels, because the failure this guards against — the triangle that
    straddles the projection's branch cut at the back pole — fills the *centre* of the disc, where the marker is not.

    The other two fisheye modes are deliberately not here: an orthographic fisheye's domain stops at a quarter turn, so
    it cannot see behind itself, and a stereographic one puts the back pole at infinity (``r = 2 f tan(theta/2)``), so
    it has no pixel for it either. Those are properties of the maps, asserted in ``tests/hardware/test_lens.py``.
    """
    box = _box((0.4, 0.4, 0.4), (255, 0, 0))
    behind = [Placed(box, np.array([-1.0, 0.0, 0.0]), IDENTITY)]
    view = dict(eye=(0.0, 0.0, 0.0), lookat=(1.0, 0.0, 0.0), width=240, height=240)
    pinhole = Camera(**view, focal=30.0)
    assert _red_pixels(render_frame(Scene(placed=behind, camera=pinhole)))[0] == 0, "a pinhole drew behind itself"

    lens = LensModel.from_focal_px(30.0, width=240, height=240, mode=mode)
    expected = 30.0 * math.pi if mode == MODE_FISHEYE_EQUIDISTANT else 2.0 * 30.0
    fisheye = Camera(**view, lens=lens)
    radii = _red_radii(render_frame(Scene(placed=behind, camera=fisheye)), lens.centre)
    assert radii.size > 200, f"{mode} drew {radii.size} pixels of a marker a half turn off the axis"
    assert radii.min() > 0.5 * expected, "the marker was drawn near the axis, which is where a branch-cut artefact goes"
    assert radii.max() < expected + 20.0, "the marker was smeared outwards past where the map puts it"


@pytest.mark.parametrize("mode", PROJECTION_MODES)
def test_every_projection_mode_draws_the_object_it_can_see(mode: str) -> None:
    """All eight modes render a frame with the object in it, and each is a different picture.

    The instrument is the red pixel count and the red centroid: a mode that drew nothing, or drew the scene mirrored, or
    collapsed it to a line would fail one of them. The box is in front and 25 degrees off the axis, which every mode
    covers — the narrowest here is the pinhole at 90 degrees across — so any mode that misses it is wrong rather than
    out of its field of view. The orthographic mode is built from a scale in pixels per metre instead of a field of
    view, because a parallel projection has no angle to state: 160 px/m over 320 px covers 2 x 2 m, which holds the box.
    """
    box = _box((0.3, 0.3, 0.3), (255, 0, 0))
    placed = [Placed(box, np.array([1.5, 0.7, 0.0]), IDENTITY)]
    if mode == MODE_ORTHOGRAPHIC:
        lens = LensModel.from_focal_px(160.0, width=320, height=320, mode=mode)
    else:
        lens = LensModel.from_fov(mode, 100.0, width=320, height=320)
    camera = Camera(eye=(0.0, 0.0, 0.0), lookat=(1.0, 0.0, 0.0), width=320, height=320, lens=lens)
    image = render_frame(Scene(placed=placed, camera=camera))
    assert _red_pixels(image)[0] > 100, f"{mode} drew {_red_pixels(image)[0]} pixels of a box every mode can see"
    # The object is 0.7 m to the camera's **left** (`+y` is left), so it is drawn left of the image centre in every
    # mode: a mode that mirrored the scene would draw it right.
    assert _red_centroid(image)[0] < 160.0


def test_a_triangle_across_a_panoramas_seam_is_dropped_rather_than_smeared(monkeypatch) -> None:
    """The wrap-around, which is the one artefact a polygon rasteriser adds to a projection.

    An equirectangular image is 360 degrees of longitude wide, so a wall two metres *behind* the camera sits at the
    image's two edges at once: its left half at 180 degrees and its right half at -180, which are the same direction.
    Subdivided, that wall is drawn correctly on both edges — measured, 168 red pixels spanning columns 0 to 359. As a
    **single quad** its one triangle has vertices on both sides of the wrap, and filling it would paint a one-pixel
    streak across the entire frame; that is what the discontinuity guard drops, and with the mesh coarse enough to have
    such a triangle the frame comes back empty.
    """
    import visualization.software as software
    from visualization.software import MAX_EDGE

    wall = Mesh(
        points=np.array([[-2.0, -0.1, 0.0], [-2.0, 0.1, 0.0], [-2.0, 0.1, 1.0], [-2.0, -0.1, 1.0]]),
        faces=np.array([[0, 1, 2], [0, 2, 3]]),
        colour=(255, 0, 0),
    )
    lens = LensModel.from_fov(MODE_PANORAMIC, 360.0, width=360, height=180)
    camera = Camera(eye=(0.0, 0.0, 0.0), lookat=(1.0, 0.0, 0.0), width=360, height=180, lens=lens)
    scene = Scene(placed=[Placed(wall, np.zeros(3), IDENTITY)], camera=camera)

    columns = np.nonzero(_red_mask(render_frame(scene)))[1]
    assert columns.size > 100, "the subdivided wall was not drawn at all, so this test would assert nothing"
    assert columns.min() < 10 and columns.max() > 350, (
        f"the wall behind the camera was drawn between columns {columns.min()} and {columns.max()}, and a wall at 180 "
        f"degrees belongs at both edges of the image"
    )

    monkeypatch.setattr(software, "MAX_EDGE", 10.0)
    coarse = _red_mask(render_frame(scene))
    assert not coarse.any(), (
        f"{int(coarse.sum())} pixels were filled by a triangle whose vertices are on both sides of the seam"
    )
    assert MAX_EDGE == 0.02, "the threshold the guard is measured against is the shipped one, not this test's"


def test_an_orthographic_frame_culls_by_its_view_direction_and_not_by_a_ray_to_the_eye():
    """Why the orthographic mode needs its own cull test, with the object that tells the two apart.

    Its rays are parallel, so a face is visible when its normal points back along the view direction — for every pixel
    in the image. The converging test this renderer uses for every other mode asks the normal against the vector from
    the eye to the face, which for an object far off the axis points sideways: it keeps the face that faces the axis,
    and that face projects to a *line* under a parallel projection, so the object vanishes. The scale is 12 px/m — a
    20 x 20 m frame — so that an object 8 m to the side is inside the picture at all.
    """
    box = _box((2.0, 2.0, 2.0), (255, 0, 0))
    orthographic = LensModel.from_focal_px(12.0, width=240, height=240, mode=MODE_ORTHOGRAPHIC)
    assert orthographic.orthographic_extent_m == pytest.approx((20.0, 20.0))
    camera = Camera(eye=(0.0, 0.0, 0.0), lookat=(1.0, 0.0, 0.0), width=240, height=240, lens=orthographic)
    off_axis = [Placed(box, np.array([0.0, 8.0, 0.0]), IDENTITY)]
    assert _red_pixels(render_frame(Scene(placed=off_axis, camera=camera)))[0] > 100, "the box was culled away"
    # A parallel projection draws what is behind the camera as readily as what is in front of it.
    behind = [Placed(box, np.array([-3.0, 0.0, 0.0]), IDENTITY)]
    assert _red_pixels(render_frame(Scene(placed=behind, camera=camera)))[0] > 100
    pinhole = Camera(eye=(0.0, 0.0, 0.0), lookat=(1.0, 0.0, 0.0), width=240, height=240, focal=12.0)
    assert _red_pixels(render_frame(Scene(placed=behind, camera=pinhole)))[0] == 0


def test_a_barrel_distortion_pulls_an_off_axis_object_towards_the_centre_of_the_frame():
    """The distortion in the renderer, measured as the one thing it must do: bend the picture.

    On a small object the distortion is nearly uniform, so what it does is move the object: with a negative ``k1`` —
    barrel, the sign a wide-angle lens reports — the recorded radius is ``r (1 + k1 r^2)``, which is *smaller* than the
    ideal one, so an off-axis object moves towards the image centre. It is asserted as a distance from the centre, which
    is the quantity the coefficient acts on, and the ideal frame is the control that the renderer was drawing anything
    at all.
    """
    box = _box((0.2, 0.2, 0.2), (255, 0, 0))
    placed = [Placed(box, np.array([1.5, 0.9, 0.0]), IDENTITY)]
    ideal = Camera(eye=(0.0, 0.0, 0.0), lookat=(1.0, 0.0, 0.0), width=320, height=320, focal=200.0)
    barrel = Camera(
        eye=(0.0, 0.0, 0.0),
        lookat=(1.0, 0.0, 0.0),
        width=320,
        height=320,
        lens=LensModel.from_focal_px(200.0, width=320, height=320, distortion=Distortion(radial=(-0.3, 0.0, 0.0))),
    )
    straight = _red_centroid(render_frame(Scene(placed=placed, camera=ideal)))
    bent = _red_centroid(render_frame(Scene(placed=placed, camera=barrel)))
    centre = (160.0, 160.0)
    straight_distance = math.dist(straight, centre)
    bent_distance = math.dist(bent, centre)
    assert straight_distance > 50.0, "the object is not far enough off-axis for the distortion to move it measurably"
    assert bent_distance < straight_distance - 5.0, (
        f"barrel distortion moved the object from {straight_distance:.1f} px to {bent_distance:.1f} px off centre"
    )


def test_subdivide_bounds_every_edge_and_preserves_the_surface():
    """The fix itself: same surface, small enough triangles that one depth can stand for one triangle."""
    from visualization.software import subdivide

    triangle = np.array([[0.0, 0.0, 0.0], [1.2, 0.0, 0.0], [0.0, 0.8, 0.0]])
    faces = np.array([[0, 1, 2]])
    points, split = subdivide(triangle, faces, 0.05)

    corners = points[split]
    edges = np.linalg.norm(corners - np.roll(corners, -1, axis=1), axis=2)
    assert edges.max() <= 0.05, "an edge longer than the limit survived"
    assert len(split) > 100, "a 1.2 m triangle should not survive in four pieces"

    def area(points, faces):
        corners = points[faces]
        return float(np.linalg.norm(np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=1).sum() / 2.0)

    assert area(points, split) == pytest.approx(area(triangle, faces), rel=1e-12), (
        "subdivision must not move the surface, only cut it finer"
    )


def test_a_mesh_caches_its_subdivision():
    """Every frame of a video re-uses the same meshes, so the cut has to be paid for once."""
    box = _box((1.0, 1.0, 1.0), (255, 255, 255))
    first = box.subdivided(0.05)
    second = box.subdivided(0.05)
    assert first[0] is second[0] and first[1] is second[1]
    assert box.subdivided(0.2)[1].shape[0] < first[1].shape[0], "a coarser limit has to cut less"

