"""Where a camera is: what one whole entry states, and how that statement composes.

A camera is one entry in a task config's ``sensors:`` block, and its placement is part of that entry — the frame it is
bolted to (``bind``), whose axes the placement is stated in (``frame``), and the placement itself
(``eye``/``lookat``/``up``), in ``SensorCfg``'s own field names (`docs/04-hardware` §13). **The tier carries no camera
of its own**, so there is no calibration for a run to overlay a placement on: the two mounts this project measured are
entries in the sheet that states them, and an entry that leaves a field out is refused by name rather than defaulted.

What is worth checking without a scene is therefore what a *whole* statement means: a stated ``eye`` is absolute and
not a delta, a ``lookat`` becomes the view direction, ``up`` is a roll, ``bind`` decides what carries the camera and
``frame`` whose axes the placement is in — and every way a placement can describe no camera is a refusal with the field
named rather than a frame from a direction nobody stated.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from hardware.robots.franka import FRANKA_EE_BODY
from hardware.sensors.camera import (
    CAMERA_CLIPPING_RANGE,
    FRAME_ABSOLUTE,
    FRAME_RELATIVE,
    ROBOT_PRIM_NAME,
    CameraMount,
    bind_segments,
    camera_cfg,
    camera_mounts,
)
from tasks.config_file import load_task_config

SHEET = Path(__file__).resolve().parents[2] / "examples" / "configs" / "move-cup.yml"
"""The sheet that states both shipped cameras: the one home of their placements."""

_CFG = load_task_config(SHEET)
WRIST_ENTRY = _CFG.sensors.entry("wrist")
SCENE_ENTRY = _CFG.sensors.entry("scene")
SHIPPED = _CFG.sensors.resolved_mounts()
_BY_NAME = {mount.name: mount for mount in SHIPPED}
WRIST_CAMERA = _BY_NAME["wrist"]
SCENE_CAMERA = _BY_NAME["scene"]


def _scene_camera(**restated) -> CameraMount:
    """Returns the mount a whole statement of the scene camera — with ``restated`` fields — resolves to.

    The sheet's own entry with the fields a test moves written out. The result is still one whole entry with every
    field of its mount stated, which is what an entry has to be: one that left a field out would be refused rather than
    inherit the sheet's, and that refusal is what ``test_camera_cfg`` pins.
    """
    return camera_mounts((replace(SCENE_ENTRY, **restated),))[0]


def _wrist_camera(**restated) -> CameraMount:
    """Returns the mount a whole statement of the hand-bolted camera — with ``restated`` fields — resolves to."""
    return camera_mounts((replace(WRIST_ENTRY, **restated),))[0]


def _unit(vector) -> np.ndarray:
    """Returns a vector normalised, for comparing directions rather than their lengths."""
    array = np.asarray(vector, float)
    return array / float(np.linalg.norm(array))


def test_an_entries_eye_is_absolute_and_its_lookat_becomes_the_view_direction():
    """`eye` **is** the mount's position and `lookat - eye` is the direction, normalised.

    The aim is checked against the *world* row of the sheet's scene camera, whose `(0.56, 0, 0.05)` is stated in the
    same frame: an entry that states the sheet's own two numbers back gets a camera that points exactly where the
    sheet's does, and one that states a different eye gets the camera it stated — not a displacement of the sheet's.
    """
    moved = _scene_camera(eye=(1.0, -1.0, 0.8), lookat=(0.56, 0.0, 0.05))
    assert moved.position == (1.0, -1.0, 0.8)
    assert float(np.linalg.norm(moved.forward)) == pytest.approx(1.0)
    assert moved.forward == pytest.approx(tuple(-_unit(np.array([1.0, -1.0, 0.8]) - np.array([0.56, 0.0, 0.05]))))
    assert moved.up == SCENE_CAMERA.up, "a placement says nothing about roll, so the entry's own hint stands"
    assert moved.lens == SCENE_CAMERA.lens, "and nothing about optics"

    # The sheet's own numbers stated back are the sheet's own camera, to float32 rounding.
    same = _scene_camera(eye=SCENE_CAMERA.position, lookat=(0.56, 0.0, 0.05))
    assert same.forward == pytest.approx(SCENE_CAMERA.forward)
    assert same.clipping_range == SCENE_CAMERA.clipping_range


def test_an_entry_that_states_no_near_plane_takes_the_tiers_own():
    """The wrist entry's 57.4 mm is the far side of the palm *it* is inside, so a camera in the open air gets 5 mm.

    ``clipping_range`` is a fact about the body the lens sits inside rather than about a projection, so it is stated by
    the entry and travels with it: :func:`camera_mounts` neither invents one nor second-guesses the one it is given.
    """
    assert WRIST_CAMERA.clipping_range[0] > CAMERA_CLIPPING_RANGE[0], "the entry's own near plane is not the default"
    open_air = _scene_camera()
    assert open_air.clipping_range == CAMERA_CLIPPING_RANGE, "an entry that states no range takes the tier's own"

    # The authored prim agrees: `camera_cfg` reads the near plane off the mount it is given, so there is one answer.
    assert camera_cfg(open_air).spawn.clipping_range == pytest.approx(CAMERA_CLIPPING_RANGE)
    assert camera_cfg(WRIST_CAMERA).spawn.clipping_range == pytest.approx(WRIST_CAMERA.clipping_range)
    # A hand-frame camera somewhere else keeps the range its entry states, because the statement is the entry's.
    assert _wrist_camera(eye=(0.10, 0.0, 0.05)).clipping_range == WRIST_CAMERA.clipping_range


def test_an_entries_up_is_a_roll_and_the_prim_follows_it():
    """`up` is a placement like any other: the camera stays where it is and only its image's orientation changes."""
    rolled = _scene_camera(up=(1.0, 0.0, 0.0))
    assert rolled.position == SCENE_CAMERA.position
    assert rolled.forward == SCENE_CAMERA.forward
    assert rolled.up == (1.0, 0.0, 0.0)
    assert camera_cfg(rolled).offset.rot != camera_cfg(SCENE_CAMERA).offset.rot, "the prim's orientation followed it"


def test_a_placement_that_describes_no_camera_is_refused_with_the_field_named():
    """Three ways a placement is not a camera, each refused by the field it is about.

    A 2-vector would otherwise raise from a numpy broadcast frames later, and an aim onto the eye itself is no direction
    at all — the case where the frame would come from whichever perpendicular the renderer happened to pick. A string
    is not a vector either, and it is the shape a config file can produce.
    """
    with pytest.raises(ValueError, match="three numbers"):
        _scene_camera(eye=(1.0, 0.0))
    with pytest.raises(ValueError, match="three numbers"):
        _scene_camera(eye="1.0,0.0,0.0")
    with pytest.raises(ValueError, match="has no direction"):
        _scene_camera(eye=(1.0, 0.0, 0.0), lookat=(1.0, 0.0, 0.0))
    with pytest.raises(ValueError, match="three numbers"):
        _scene_camera(up=(0.0, 1.0))
    # The same statements read off a plain mapping, which is what a command line or a probe has: one vocabulary.
    with pytest.raises(ValueError, match="three numbers"):
        camera_mounts(
            {
                "scene": {
                    "bind": "world",
                    "eye": (1.62, -1.34, 1.02),
                    "lookat": (0.56, 0.0, 0.05),
                    "up": (0.0, 1.0),
                    "projection": "perspective",
                    "fov_deg": 58.109208,
                    "width": 480,
                    "height": 270,
                }
            }
        )


def test_an_eye_is_absolute_and_not_a_delta():
    """Two runs that put the same camera in the same place are the same camera, whatever the sheet's own offset is.

    This is what makes a study's camera axis a number the config holds once: a placement that *displaced* the entry's
    own eye would make the picture a function of a number (the sheet's mount) that a config author never wrote down.
    """
    absolute = SCENE_CAMERA.position
    assert absolute == (1.62, -1.34, 1.02)
    assert _scene_camera(eye=absolute, lookat=(0.56, 0.0, 0.05)).position == absolute
    assert _scene_camera(eye=(1.62, -1.34, 0.02), lookat=(0.56, 0.0, 0.05)).position == (1.62, -1.34, 0.02)
    # The eye is in the frame the entry's `bind` names, which for the wrist camera is the hand's own.
    assert _wrist_camera(eye=(0.10, 0.0, 0.05)).position == (0.10, 0.0, 0.05)


def test_a_lens_and_a_placement_are_two_halves_of_one_entry_and_both_land():
    """The lens and the placement are two independent halves of one statement, and the entry states both.

    A run may re-lens a camera, move it, or both; the entry's own lens beats the run-wide one and the placement has
    only one home. Measured on the same camera, so this is the composition rather than two separate resolutions.
    """
    both = _scene_camera(
        eye=(1.2, -1.1, 0.9),
        lookat=(0.56, 0.0, 0.05),
        projection="fisheye_equidistant",
        fov_deg=120.0,
        width=240,
        height=135,
    )
    assert (both.width, both.height) == (240, 135)
    assert both.lens.mode == "fisheye_equidistant"
    assert both.lens.horizontal_fov_deg == pytest.approx(120.0)
    assert both.position == (1.2, -1.1, 0.9)
    assert both.forward == pytest.approx(tuple(-_unit(np.array([1.2, -1.1, 0.9]) - np.array([0.56, 0.0, 0.05]))))
    assert both.up == SCENE_CAMERA.up, "the lens was re-framed and the roll was not"

    # ... and the run-wide lens reaches an entry that states none, without touching what the entry did state.
    run_wide = camera_mounts(
        (replace(SCENE_ENTRY, projection=None, fov_deg=None, eye=(1.2, -1.1, 0.9), lookat=(0.56, 0.0, 0.05)),),
        projection="fisheye_equidistant",
        fov_deg=120.0,
    )[0]
    assert run_wide.lens.mode == "fisheye_equidistant"
    assert run_wide.lens.horizontal_fov_deg == pytest.approx(120.0)
    assert run_wide.position == (1.2, -1.1, 0.9)
    assert run_wide.up == SCENE_CAMERA.up


def test_an_entry_states_what_carries_a_camera_and_whose_axes_it_is_placed_in():
    """``bind`` is the frame the camera is bolted to and ``frame`` the axes its placement is stated in.

    Both are the entry's own fields, so a run says them once and nothing is inherited: ``world`` is the one bind that is
    not a frame of the scene, and an absolutely framed mount keeps its stated orientation while riding the bind's
    position (``hardware.sensors.camera``).
    """
    assert _scene_camera(bind="Table").bind == "Table"
    assert _wrist_camera(bind="Table").bind == "Table"
    assert _scene_camera(bind="world").bind is None
    assert _wrist_camera(bind="world").bind is None

    assert WRIST_CAMERA.frame == FRAME_RELATIVE, "the sheet's own entry is bolted, so it rolls with the hand"
    levelled = _wrist_camera(frame=FRAME_ABSOLUTE)
    assert levelled.frame == FRAME_ABSOLUTE and levelled.bind == WRIST_CAMERA.bind


def test_a_frame_that_is_not_one_of_the_two_and_a_bind_that_is_not_a_path_are_refused():
    """Both are statements that would otherwise be composed into a camera nobody asked for."""
    with pytest.raises(ValueError, match="states frame="):
        _scene_camera(frame="levelled")
    with pytest.raises(ValueError, match="every segment"):
        _scene_camera(bind="Robot//panda_hand")
    with pytest.raises(ValueError, match="every segment"):
        _scene_camera(bind="Table/")


def test_a_relative_entry_is_composed_under_the_bind_and_a_levelled_one_is_not():
    """The whole of what ``frame`` means, in one pose: the bind's rotation enters one and not the other.

    The bind is put a half turn from the world — the hand's ``+z`` pointing at world ``-z`` — and the stated camera is
    100 mm along its own axis. A bolted camera is then 100 mm *below* the frame and looking down; a levelled one is
    100 mm above it and still looking along the world axis it was stated in, which is what "rides the frame's position
    and keeps its own orientation" means as a pose.
    """
    half_turn = np.diag([1.0, -1.0, -1.0])
    origin = np.array([0.25, -0.5, 1.0])
    tied = _wrist_camera(eye=(0.0, 0.0, 0.1), lookat=(0.0, 0.0, 0.2), up=(1.0, 0.0, 0.0))
    levelled = _wrist_camera(eye=(0.0, 0.0, 0.1), lookat=(0.0, 0.0, 0.2), up=(1.0, 0.0, 0.0), frame=FRAME_ABSOLUTE)

    bolted = tied.pose(origin, half_turn)
    assert bolted.eye == pytest.approx((0.25, -0.5, 0.9))
    assert bolted.lookat == pytest.approx((0.25, -0.5, -0.1)), "the view direction rolled with the frame"

    flat = levelled.pose(origin, half_turn)
    assert flat.eye == pytest.approx((0.25, -0.5, 1.1)), "the position rode the frame"
    assert flat.lookat == pytest.approx((0.25, -0.5, 2.1)), "and the orientation did not"

    # Both are refused the frame they do not have, which is the one thing `pose` will not guess at.
    with pytest.raises(ValueError, match="needs that frame's position and rotation"):
        tied.pose()


def test_a_bind_is_split_into_the_frame_it_starts_at_and_the_path_under_it():
    """One home for the rule, because the prim path, a scene's check and two tools all split a bind."""
    assert bind_segments(None) == (None, ())
    assert bind_segments("") == (None, ())
    assert bind_segments("Table") == ("Table", ())
    assert bind_segments("Robot/panda_hand") == ("Robot", ("panda_hand",))
    assert bind_segments("Robot") == ("Robot", ())
    assert WRIST_CAMERA.bind == f"{ROBOT_PRIM_NAME}/{FRANKA_EE_BODY}"
    assert bind_segments(SCENE_CAMERA.bind) == (None, ())
