"""The camera tier the shipped sheet states: the two mounts this project measured, and what each frames.

Module 04's camera tier, and the part of it that can be checked without a simulator — which is the point. The tier
carries no camera of its own: a camera is an *entry* in a task config's ``sensors:`` block, naming a rigid transform on
a body or in the world plus a lens, and the two mounts this project measured live as data in the sheet that states them
(``examples/configs/move-cup.yml``, ``docs/04-hardware`` §13.1). So this file reads that sheet, and the numbers asserted
below are the numbers a run is handed — geometry, which a frame cannot be argued about: "the jaws lie across the image
at every wrist roll", "the object is in the middle of the frame", "the mount is behind the tool point and looking at
it", "the scene camera is fixed in the world and aims at the workspace".

**Why the sheet and not the test's own literals.** A literal here would be a second home for a measurement, and the two
homes could drift with neither being wrong; the sheet is the one home, and it is also what a run is handed. The tests
that move one field — a fisheye in place of a pinhole, a re-aimed camera — restate a *whole* entry from the sheet's own,
because an entry that leaves a field out is refused rather than defaulted.

**Why the up-vector is asserted and not just the offset.** This task's approach axis is within 5.3 degrees of straight
down through the whole top-down cycle, which is the direction a world up-hint cannot resolve: the hint and the view
direction are antiparallel, so the projection falls back to a perpendicular of its own choosing. The picture still looks
like a wrist view — the object is in frame and lit — while the jaws are arranged by that fallback. Measured through the
projection, the fallback puts them **across** the image and the mount's own axis puts them **down** it: the same scene,
the same instant, two different pictures, and only a projection tells them apart.

**This file is the mounts and what each frames; the camera tier is split by subject across the files beside it.** The
lens a run states — run-wide, per entry, and which wins — is `test_camera_lens_override.py`, the entries a run carries
and the order they resolve in `test_camera_entries.py`, and the frames a sensor produces and the tier reads
`test_camera_tier_readers.py`; the sheet all four read, with the mounts it resolves to, is `_camera_scene.py`.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from hardware.robots.franka import FRANKA_EE_BODY, FRANKA_FINGER_MIDPOINT_HAND_Z
from hardware.sensors import rays
from hardware.sensors.camera import (
    ROBOT_PRIM_NAME,
    CameraMount,
)
from visualization.software import Camera

from _camera_scene import SCENE_CAMERA, SHIPPED, WRIST_CAMERA


#: Hand-frame position of the object while it is held, measured over the cycle.
OBJECT_IN_HAND = np.array([0.002, 0.000, 0.1073])

#: How far behind the finger midpoint the wrist mount's framing was chosen at [m] (``docs/04-hardware`` §13.1).
#: The sheet states the eye this implies, 0.0084 m; this is the number the framing shares in
#: :mod:`hardware.sensors.camera` were measured against, restated so the arithmetic is checked and not just the result.
WRIST_BACKOFF_M = 0.050


def _about(axis: np.ndarray, degrees: float) -> np.ndarray:
    """Returns a rotation matrix of ``degrees`` about an ``axis`` (Rodrigues)."""
    angle = math.radians(degrees)
    unit = np.asarray(axis, float) / np.linalg.norm(axis)
    cross = np.array(
        [[0.0, -unit[2], unit[1]], [unit[2], 0.0, -unit[0]], [-unit[1], unit[0], 0.0]]
    )
    return np.eye(3) + math.sin(angle) * cross + (1.0 - math.cos(angle)) * (cross @ cross)


def _top_down(roll: float, tip: float = 0.0) -> np.ndarray:
    """Returns a hand rotation whose approach axis points down and is ``tip`` degrees off vertical.

    The shipped top-down cycle holds the hand that way: descent through release keep ``hand z`` within 5.3 degrees of
    straight down, and the wrist turns about it as the arm carries the object.
    """
    return _about(np.array([1.0, 0.0, 0.0]), 180.0 - tip) @ _about(np.array([0.0, 0.0, 1.0]), roll)


def _fields(mount: CameraMount) -> dict:
    """Returns a mount's fields as a dictionary, for building a variant of it.

    ``CameraMount`` is a frozen slotted dataclass, so ``dataclasses.replace`` would raise on a field that does not
    exist; writing the fields out is what keeps a variant honest about which one was changed.
    """
    return {
        "name": mount.name,
        "bind": mount.bind,
        "position": mount.position,
        "forward": mount.forward,
        "up": mount.up,
        "lens": mount.lens,
        "frame": mount.frame,
    }


def _world(points: np.ndarray, rotation: np.ndarray) -> np.ndarray:
    """Returns hand-frame points in the world, for a hand at the origin with the given rotation.

    The mount's own frame is the *hand's*, and so are these points — the fingers, the object. The projection takes world
    points, so the rotation has to be applied explicitly; projecting a hand-frame point as if it were a world one is a
    real error and not a subtlety, and it is the one this helper exists to make impossible to write by accident.
    """
    return np.asarray(points, float) @ rotation.T


def _panel(mount: CameraMount, rotation: np.ndarray | None = None) -> Camera:
    """Returns the software camera for a mount, placed at the origin.

    A body-mounted camera is placed by the bind's rotation; a world-fixed one is already placed and takes no bind at
    all, which is the difference :meth:`CameraMount.pose` refuses to blur.
    """
    pose = mount.pose() if mount.bind is None else mount.pose(np.zeros(3), rotation)
    return Camera(
        eye=pose.eye, lookat=pose.lookat, up=pose.up, width=mount.width, height=mount.height, focal=mount.focal_px
    )


def test_it_is_bolted_to_the_hand_and_looks_down_the_approach_axis():
    """A wrist camera is on the wrist, and the hand's ``+z`` is the axis the fingers reach along."""
    assert WRIST_CAMERA.bind == f"{ROBOT_PRIM_NAME}/{FRANKA_EE_BODY}"
    assert WRIST_CAMERA.forward == (0.0, 0.0, 1.0), "the hand's +z is the approach axis; anything else is a guess"
    assert WRIST_CAMERA.position[:2] == (0.0, 0.0), "the mount is on the axis, which is where the hand is not"


def test_it_sits_behind_the_tool_point_by_the_distance_its_framing_was_chosen_at():
    """The one number in the mount that is a choice, checked against the constant it is made of.

    The shares it was chosen on: the object covers 57 % of the frame and the jaws 19 % at this distance, against 82/10
    at 30 mm behind the tool point and 36/19 at 70 mm, at the grasp. The sheet states the eye this arithmetic produces —
    8.4 mm — and the arithmetic is what says why it is 8.4 and not 5.84.
    """
    assert WRIST_CAMERA.position[2] == pytest.approx(0.0084)
    assert WRIST_CAMERA.position == pytest.approx((0.0, 0.0, FRANKA_FINGER_MIDPOINT_HAND_Z - WRIST_BACKOFF_M))
    assert WRIST_CAMERA.position[2] < FRANKA_FINGER_MIDPOINT_HAND_Z, "the camera is forward of its own tool point"


def test_the_jaws_lie_across_the_image_at_every_wrist_roll():
    """What the mount's own up-vector buys, measured through the projection the renderer uses.

    The two fingers are 80 mm apart; if they are separated **across** the image the jaws read as jaws, and if they are
    separated **down** it they read as two prongs above and below the object. The mount's axis is perpendicular to the
    jaw axis by construction, so the separation is entirely horizontal at any roll — including the rolls where the
    projection's own up-hint has no opinion.
    """
    fingers = np.array(
        [[0.0, 0.04, FRANKA_FINGER_MIDPOINT_HAND_Z], [0.0, -0.04, FRANKA_FINGER_MIDPOINT_HAND_Z]]
    )
    for roll in (0.0, 45.0, 90.0, 180.0, 270.0):
        for tip in (0.0, 5.3):
            rotation = _top_down(roll, tip)
            camera = _panel(WRIST_CAMERA, rotation)
            pixels, depth, _ = camera.project(_world(fingers, rotation))
            assert (depth > 0.0).all(), f"a finger is behind the camera at roll {roll:g}, tip {tip:g}"
            across = abs(pixels[0][0] - pixels[1][0])
            down = abs(pixels[0][1] - pixels[1][1])
            assert across > 80.0, f"the jaws are only {across:.1f} px apart at roll {roll:g}, tip {tip:g}"
            assert down < 1.0e-6, (
                f"at roll {roll:g}, tip {tip:g} the jaws are {down:.3f} px apart down the image, so they are not lying "
                "across it"
            )


def test_a_world_up_hint_would_arrange_the_jaws_by_a_fallback_instead():
    """The contrast, so the choice above is not a preference: the alternative is measurably a different picture.

    With the same hand pose — the top-down one this task actually runs — a world up-hint is antiparallel to the view
    direction, the projection discards it as degenerate, and the jaws come out **down** the image by hundreds of pixels.
    """
    fingers = np.array(
        [[0.0, 0.04, FRANKA_FINGER_MIDPOINT_HAND_Z], [0.0, -0.04, FRANKA_FINGER_MIDPOINT_HAND_Z]]
    )
    world_up = CameraMount(**{**_fields(WRIST_CAMERA), "up": (0.0, 0.0, 1.0)})
    rotation = _top_down(roll=0.0)
    placed = _world(fingers, rotation)

    mounted, mounted_depth, _ = _panel(WRIST_CAMERA, rotation).project(placed)
    world, world_depth, _ = _panel(world_up, rotation).project(placed)
    assert (mounted_depth > 0.0).all() and (world_depth > 0.0).all()

    assert abs(mounted[0][1] - mounted[1][1]) < 1.0e-6
    assert abs(world[0][1] - world[1][1]) > 100.0, (
        "the world up-hint arranged the jaws across the image too, so there is nothing to distinguish and this contrast "
        "no longer shows what the mount's up-vector is for"
    )


def test_the_object_is_in_the_middle_of_the_frame_while_it_is_held():
    """The check that stands in for looking at the video.

    The held object's measured hand-frame position is 2 mm off the approach axis at 107.3 mm from the hand origin, which
    at this focal length is **6.5 px** of image offset; the bound below is that with room for the mount's own tolerance,
    and it is a bound on the *centre* of the panel rather than on the panel — a camera aimed past the grasp can have the
    object in frame at an edge and that is not the same claim.
    """
    for roll in (0.0, 45.0, 90.0, 225.0):
        for tip in (0.0, 5.3):
            rotation = _top_down(roll, tip)
            camera = _panel(WRIST_CAMERA, rotation)
            pixels, depth, _ = camera.project(_world(OBJECT_IN_HAND[None, :], rotation))
            assert depth[0] > 0.0
            u, v = (float(value) for value in pixels[0])
            assert abs(u - camera.width / 2.0) < 40.0, (
                f"at roll {roll:g}, tip {tip:g} the object is {u:.1f} px across a {camera.width} px panel"
            )
            assert abs(v - camera.height / 2.0) < 40.0, (
                f"at roll {roll:g}, tip {tip:g} the object is {v:.1f} px down a {camera.height} px panel"
            )


def test_the_mount_reports_the_optics_the_reference_camera_declares():
    """A focal length is meaningless without its sensor; the pair is what the field of view is.

    The reference camera is ``PinholeCameraCfg(focal_length=1.6, horizontal_aperture=2.4)`` — the tier's own design
    numbers — which is 320 px on a 480-wide sensor, and 73.74 degrees across it. An entry states that lens as the angle
    (:attr:`~hardware.sensors.kinds.SensorCfg.fov_deg`), so the pair in metres below is a unit focal length and the
    sensor width that ratio costs (:meth:`~hardware.sensors.lens.LensModel.from_fov`): only the ratio is ever read, and
    it is the ratio 1.6/2.4 that has to survive.
    """
    assert (WRIST_CAMERA.width, WRIST_CAMERA.height) == (480, 270)
    assert WRIST_CAMERA.focal_length / WRIST_CAMERA.horizontal_aperture == pytest.approx(1.6 / 2.4)
    assert WRIST_CAMERA.focal_px == pytest.approx(320.0)
    assert WRIST_CAMERA.horizontal_fov_deg == pytest.approx(73.7398, abs=1e-4)


def test_a_pose_carries_the_parent_transform_and_orthogonalises_its_own_up():
    """The composition, and the one thing that is not taken on trust: the image's up hint.

    A mount is rigid, so its pose in the world is the parent's transform applied to it — including the rotation, which
    is what makes the camera follow the wrist rather than the world. The up hint is orthogonalised against the optical
    axis because it is a hint to a projection that subtracts its component along the view direction: a mount whose two
    directions had drifted apart would tilt the image, and nothing downstream would report it.
    """
    position = np.array([0.3, -0.2, 0.5])
    rotation = _about(np.array([1.0, 1.0, 0.0]), 35.0)
    pose = WRIST_CAMERA.pose(position, rotation)

    assert pose.eye == pytest.approx(tuple(position + rotation @ np.array(WRIST_CAMERA.position)))
    direction = np.array(pose.lookat) - np.array(pose.eye)
    assert np.linalg.norm(direction) == pytest.approx(1.0), "the lookat is one metre along the optical axis"
    assert direction == pytest.approx(rotation @ np.array(WRIST_CAMERA.forward)), "the mount did not rotate with its parent"

    up = np.array(pose.up)
    assert np.linalg.norm(up) == pytest.approx(1.0)
    assert float(np.dot(up, direction)) == pytest.approx(0.0, abs=1e-12)

    skewed = CameraMount(**{**_fields(WRIST_CAMERA), "up": (1.0, 0.0, 0.3)})
    skewed_pose = skewed.pose(position, rotation)
    skewed_up = np.array(skewed_pose.up)
    skewed_direction = np.array(skewed_pose.lookat) - np.array(skewed_pose.eye)
    assert np.linalg.norm(skewed_up) == pytest.approx(1.0)
    assert float(np.dot(skewed_up, skewed_direction)) == pytest.approx(0.0, abs=1e-12)


def test_a_body_mount_needs_its_parents_pose():
    """The other half of the same rule: a mount on a body cannot be placed without that body."""
    with pytest.raises(ValueError, match=FRANKA_EE_BODY):
        WRIST_CAMERA.pose()
    with pytest.raises(ValueError, match=FRANKA_EE_BODY):
        WRIST_CAMERA.pose(np.zeros(3))


def test_the_scene_camera_is_fixed_in_the_world_and_aims_at_the_workspace():
    """The second view, and the property that makes it a *scene* view rather than a third wrist pose.

    ``bind: world`` is the identity transform, so the mount's own numbers are world coordinates and no body pose can
    move it: the camera is where it is at every step of every episode, which is what "the same framing in every frame"
    means for a dataset. Its aim is checked as a ray rather than as three literals — the optical axis has to pass
    through the workspace centre at the table top, and that is the claim the forward vector encodes.
    """
    assert SCENE_CAMERA.bind is None, "a scene camera that followed a body would be a second wrist view"
    assert SCENE_CAMERA.position == (1.62, -1.34, 1.02)

    pose = SCENE_CAMERA.pose()
    assert pose.eye == pytest.approx(SCENE_CAMERA.position), "the world mount was translated by something"
    direction = np.array(pose.lookat) - np.array(pose.eye)
    assert np.linalg.norm(direction) == pytest.approx(1.0)

    # Where the optical axis crosses the table top: the workspace centre, whose cups sit around (0.5, 0, 0).
    # The bound is a micrometre, which is the rounding of the direction to nine decimals, not a tolerance on the aim.
    travel = (SCENE_CAMERA.position[2] - 0.05) / -direction[2]
    crossing = np.array(SCENE_CAMERA.position) + travel * direction
    assert crossing[:2] == pytest.approx((0.56, 0.0), abs=1e-6), f"the camera aims at {crossing[:2]}, not the workspace"
    assert travel == pytest.approx(1.96471, abs=1e-5), "the distance to the point it aims at"
    assert math.degrees(math.asin(-direction[2])) == pytest.approx(29.585, abs=1e-3), "elevation above the table"

    # A world-fixed camera has no parent, so being handed one is the same mistake as a body mount being handed none,
    # and it is refused rather than ignored: silently applying a body would move a camera the task declared fixed.
    with pytest.raises(ValueError, match="fixed in the world"):
        SCENE_CAMERA.pose(np.zeros(3), np.eye(3))


def test_the_scene_lens_is_the_field_of_view_this_tier_has_been_recording_at():
    """The mount replaces the literal the recording carried, so it has to be the same picture and not a new one.

    The video drew the world view at ``focal = 0.9 * width`` from ``(1.62, -1.34, 1.02)`` looking at
    ``(0.56, 0.0, 0.05)``. That literal is what the sheet's ``scene`` entry states, so projecting through either must land
    on the same pixels; the pair of numbers below is that ratio in the tier's lens form, and 0.9 of 480 is the 432 px
    focal. The *field of view* is what the lens pair fixes, so it does not move when the sensor resolution does: this
    test pins both, because 58.109 degrees at 480 px and at 960 px are the same picture at two resolutions and either
    one can be checked against the recording's pixels. The pixel bound is a thousandth of a pixel, which is the rounding
    of the direction to nine decimals rather than slack: what is being ruled out is a mount that frames the scene
    *roughly* the way the recordings did.
    """
    assert (SCENE_CAMERA.width, SCENE_CAMERA.height) == (480, 270)
    assert SCENE_CAMERA.focal_length / SCENE_CAMERA.horizontal_aperture == pytest.approx(0.9)
    assert SCENE_CAMERA.focal_px == pytest.approx(432.0)
    assert SCENE_CAMERA.horizontal_fov_deg == pytest.approx(58.109208, abs=1e-6)

    literal = Camera(eye=(1.62, -1.34, 1.02), lookat=(0.56, 0.0, 0.05), width=480, height=270, focal=432.0)
    mounted = _panel(SCENE_CAMERA)
    points = np.array([[0.5, 0.0, 0.0], [0.6, -0.1, 0.09], [0.4, 0.15, 0.30]])
    literal_pixels, literal_depth, _ = literal.project(points)
    mounted_pixels, mounted_depth, _ = mounted.project(points)
    assert (literal_depth > 0.0).all() and (mounted_depth > 0.0).all()
    assert mounted_pixels == pytest.approx(literal_pixels, abs=1e-3), (
        "the declared mount does not draw the frame the recording drew"
    )


def test_both_views_are_the_reference_tiers_resolution():
    """480 x 270 for every camera the sheet states, which is what the reference project's own tier declares.

    The reference is ``C:\\temp\\ViTaForge``: `envs/_base_task.py` and `envs/move_cup.py` each declare a head and a
    wrist camera, and every one of them is 480 x 270 with ``data_types=["rgb", "depth"]``. Two views of one shape are
    what makes a two-panel recording two equal tiles and a model's input one image size.
    """
    for mount in SHIPPED:
        assert (mount.width, mount.height) == (480, 270), f"{mount.name} is {mount.width}x{mount.height}"
        assert mount.width / mount.height == pytest.approx(16 / 9)
    assert WRIST_CAMERA.width == SCENE_CAMERA.width and WRIST_CAMERA.height == SCENE_CAMERA.height


def test_each_mounts_lens_is_a_pinhole_with_a_ray_for_every_pixel():
    """The four numbers a mount used to own, now read off the lens it carries — and the lens' own drawing.

    Both shipped mounts are the reference task's pinhole, because that is the camera every framing share in this module
    was measured with — not because the renderer insists. Newton's Warp tracer takes a ray grid, so any projection
    can be drawn (``hardware.sensors.rays``, and ``tests/hardware/test_rays.py`` for the boundary that survived). The
    delegation is asserted too: a mount that reported its own copy of the focal length could drift from the lens it
    projects through.
    """
    for mount in SHIPPED:
        assert mount.lens.mode == "perspective"
        assert mount.lens.is_ideal
        assert mount.lens.principal_point is None
        assert rays.limitation(mount.lens) == ""
        assert (mount.width, mount.height) == (mount.lens.width, mount.lens.height)
        assert (mount.focal_length, mount.horizontal_aperture) == mount.lens.as_sequence()
        assert mount.focal_px == mount.lens.focal_px
        assert mount.horizontal_fov_deg == mount.lens.horizontal_fov_deg
