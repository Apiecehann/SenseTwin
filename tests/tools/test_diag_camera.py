"""The camera diagnostic's own logic: what it measures, and what it calls a failure.

`tools/diag_camera.py` renders a real scene, which `tests/integration/test_camera_render.py` pays for once. This pins
the parts that decide *what the numbers mean* — the quaternion it rebuilds a pose from, the phase grouping, and above
all the failure predicate, because a diagnostic that cannot fail is a print statement. The buffer layouts it reads are
the sensor's own (:func:`hardware.sensors.camera.frames_from_sensor`), since a run records through the same reader, and
they are pinned with the camera in `tests/hardware/test_camera_tier_readers.py`.

The failure predicate is tested from both sides on purpose: each condition is fed a frame that must trip it and a frame
that must not, since a predicate that fires on everything is as useless as one that fires on nothing.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from tools.diag_camera import (
    CLEAR_COLOUR,
    POSE_TOLERANCE_MRAD,
    POSE_TOLERANCE_MM,
    TRACKING_TOLERANCE_MM,
    _by_phase,
    _changing,
    _depth_videos,
    _failures,
    _quat_matrix,
    depth_picture,
    depth_range,
    main,
)


def _entry(**overrides: object) -> dict:
    """Returns a measurement that passes every check, with fields overridden."""
    entry = {
        "view": "wrist",
        "bind": "Robot/panda_hand",
        "width": 480,
        "height": 270,
        "data_types": ["depth", "rgb"],
        "position_error_mm": 0.0,
        "orientation_error_mrad": 0.0,
        "background_share": 0.0,
        "distinct_colours": 26,
        "hit_share": 1.0,
        "depth_min_m": 0.09,
        "depth_max_m": 0.37,
        "centre_depth_m": 0.28,
    }
    entry.update(overrides)
    return entry


def test_the_quaternion_rebuilds_the_rotation() -> None:
    """The pose check compares matrices, so the rebuild has to be the standard one in ``(x, y, z, w)`` order."""
    assert _quat_matrix((0.0, 0.0, 0.0, 1.0)) == pytest.approx(np.eye(3))
    half = np.sqrt(0.5)
    # 90 degrees about +z: +x goes to +y.
    rotation = _quat_matrix((0.0, 0.0, half, half))
    assert rotation @ np.array([1.0, 0.0, 0.0]) == pytest.approx([0.0, 1.0, 0.0], abs=1e-12)


def test_a_flat_frame_of_the_clear_colour_is_a_failure() -> None:
    """This is the measured signature of a camera whose rays hit nothing, and it must never pass."""
    entry = _entry(background_share=1.0, distinct_colours=1, hit_share=0.0, depth_min_m=None, depth_max_m=None)
    failures = _failures({"wrist": entry}, {"wrist": 0.0})
    assert any("clear colour" in failure for failure in failures)
    assert any("flat image" in failure for failure in failures)


def test_a_flat_frame_that_is_not_the_clear_colour_is_also_a_failure() -> None:
    """An image of one surface is not a scene either: nothing in it can be attributed to a view."""
    failures = _failures({"wrist": _entry(distinct_colours=3, background_share=0.0)}, {"wrist": 0.0})
    assert any("flat image" in failure for failure in failures)


def test_a_misplaced_camera_is_a_failure() -> None:
    """The wrong frame shows up as a position error, which is the check that names it."""
    failures = _failures({"wrist": _entry(position_error_mm=POSE_TOLERANCE_MM + 1e-6)}, {"wrist": 0.0})
    assert any("sits" in failure for failure in failures)


def test_a_rolled_camera_is_a_failure() -> None:
    """A 90-degree roll is visible in the orientation and in nothing else this tool measures."""
    failures = _failures({"wrist": _entry(orientation_error_mrad=POSE_TOLERANCE_MRAD + 1e-6)}, {"wrist": 0.0})
    assert any("mrad off its mount" in failure for failure in failures)


def test_a_camera_that_does_not_follow_its_parent_is_a_failure() -> None:
    """The pose is right at rest and wrong once the arm moves, which is a separate condition from a misplaced prim."""
    failures = _failures({"wrist": _entry()}, {"wrist": TRACKING_TOLERANCE_MM + 1.0})
    assert any("follow its parent" in failure for failure in failures)


def test_a_good_frame_passes_every_check() -> None:
    """The other side of the predicate: the measured numbers of a working view must not trip anything."""
    assert _failures({"wrist": _entry()}, {"wrist": 2.851}) == []


def test_frames_that_do_not_change_are_reported_as_such() -> None:
    """A cached or frozen render is a picture of nothing happening, and it is the difference between two frames."""
    image = np.zeros((4, 4, 3), dtype=np.uint8)
    same = _changing([image, image.copy()])
    assert same["changed_share"] == 0.0 and same["mean_abs"] == 0.0
    moved = image.copy()
    moved[0, 0, 0] = 255
    changed = _changing([image, moved])
    assert changed["changed_share"] == pytest.approx(1.0 / 16.0)
    assert changed["mean_abs"] == pytest.approx(255.0 / 48.0)


def test_the_centre_depth_is_grouped_by_phase() -> None:
    """The trace is the instrument: one number per frame is only readable against the phase that produced it.

    Each entry carries what the ray *landed on* as well as how far, because that is how a paint is checked — and the
    colour is the phase's **median**, not its first frame's, since a phase can begin with the ray still on the table and
    end on the object.
    """
    trace = [
        (0, "descend", 0.20, (90, 90, 90)),
        (1, "descend", 0.10, (124, 91, 60)),
        (2, "close", 0.069, (124, 91, 60)),
        (3, "close", 0.069, (124, 91, 60)),
    ]
    grouped = _by_phase(trace)
    assert set(grouped) == {"descend", "close"}
    assert grouped["descend"] == {
        "min_m": 0.10,
        "max_m": 0.20,
        "first_m": 0.20,
        "samples": 2.0,
        # Two frames, so the median is the midpoint of the two: the phase is read as half table, half object.
        "centre_rgb_median": [107, 90, 75],
    }
    assert grouped["close"]["min_m"] == pytest.approx(0.069)
    assert grouped["close"]["centre_rgb_median"] == [124, 91, 60]


def test_a_depth_picture_draws_near_white_and_far_black() -> None:
    """The picture's whole content is the ramp, and five pixels state it.

    Depth is a *value* per pixel that a codec destroys, so this is a picture for a person to check the depth half with:
    the object nearer than the table reads brighter, a ray that hit nothing is black rather than the nearest tone, and a
    depth past the range clamps instead of wrapping. The scale is the caller's own measured range — a picture normalised
    per frame would flicker, and one with no stated scale says nothing.
    """
    plane = np.array([[0.10, 0.28, 1.00], [0.0, 2.00, 0.5]], dtype=np.float32)
    picture = depth_picture(plane, near_m=0.10, far_m=1.00)
    assert picture.shape == (2, 3, 3) and picture.dtype == np.uint8
    assert picture[0, 0].tolist() == [255, 255, 255], "the near end is white"
    # One linear step of the ramp: a fifth of the 0.90 m span up from the near end is 0.8 x 255 = 204, on every channel,
    # which is what makes it grey rather than a colour map's guess.
    assert picture[0, 1].tolist() == [204, 204, 204]
    assert picture[0, 2].tolist() == [0, 0, 0], "the far end is black"
    assert picture[1, 0].tolist() == [0, 0, 0], "a ray that hit nothing is black, not the nearest tone"
    assert picture[1, 1].tolist() == [0, 0, 0], "and a depth past the far end clamps to black"


def test_the_depth_range_is_the_views_own_and_excludes_what_hit_nothing() -> None:
    """The scale a picture is drawn on: the planes' own extremes, with 0.0 m — the miss sentinel — left out.

    A wrist camera 70-300 mm from what it looks at and a scene camera 2 m away cannot share a fixed range, and a sweep
    that hit nothing has no range at all rather than one of 0.0-0.0 m, which would draw every pixel white.
    """
    planes = [
        np.array([[0.0, 0.20], [0.30, 0.0]], dtype=np.float32),
        np.array([[0.05, 0.0], [0.0, 0.90]], dtype=np.float32),
    ]
    assert depth_range(planes) == pytest.approx((0.05, 0.90))
    assert depth_range([np.zeros((2, 2), dtype=np.float32)]) is None
    assert depth_range([]) is None


def test_a_depth_video_is_written_beside_the_colour_one(tmp_path) -> None:
    """The file is named for the view and the kind, and it holds the picture rather than the metres."""
    planes = [np.full((4, 4), 0.5, dtype=np.float32) for _ in range(3)]
    _depth_videos(tmp_path, {"wrist": planes}, {"wrist": (0.2, 0.8)}, 30)
    out = tmp_path / "wrist-depth.mp4"
    assert out.exists() and out.stat().st_size > 0
    assert not (tmp_path / "depth-wrist.mp4").exists(), "one name for one artefact, and it is the view's own"

    # A view that hit nothing has no picture to draw: said, not written as a black video that looks like a measurement.
    _depth_videos(tmp_path, {"scene": planes}, {"scene": None}, 30)
    assert not (tmp_path / "scene-depth.mp4").exists()


def test_naming_no_view_is_a_usage_error(monkeypatch: pytest.MonkeyPatch) -> None:
    """Asking for no camera is not a render that failed; it is a call that asked for nothing, and it is refused
    before an environment is built."""
    monkeypatch.setattr("sys.argv", ["diag_camera", "--views", ""])
    assert main() == 2


def test_a_cadence_below_one_step_is_a_usage_error(monkeypatch: pytest.MonkeyPatch) -> None:
    """Zero frames per step is a division by zero waiting to happen, and it is caught before the build."""
    monkeypatch.setattr("sys.argv", ["diag_camera", "--every", "0"])
    assert main() == 2


def test_the_clear_colour_is_the_renderers_own() -> None:
    """``GRAY_CLEAR_DATA`` is ``0xFFEEEEEE``; if the renderer's clear colour changed, this tool's background share
    would silently start measuring something else."""
    assert CLEAR_COLOUR == 0xEE


def test_the_tool_is_importable_without_a_simulator() -> None:
    """A diagnostic is run by hand as often as by a test, and importing it must not build anything."""
    import tools.diag_camera as module

    assert Path(module.__file__).name == "diag_camera.py"
    assert module.EXIT_RENDER_FAILED == 3

@pytest.mark.parametrize("bind", [None, "Robot/panda_hand"])
def test_measured_mount_can_be_reported_in_milliradians(bind, monkeypatch, capsys):
    """Measure-to-report contract, including a nonzero rotation with known units."""
    from types import SimpleNamespace
    import torch
    import tools.diag_camera_measure as measurement
    from tools.diag_camera_pictures import _report

    angle = 0.0005  # rad = 0.5 mrad; inside the diagnostic's 1 mrad tolerance
    rgb = np.arange(48, dtype=np.uint8).reshape(1, 4, 4, 3)
    depth = np.full((1, 4, 4), 0.2, dtype=np.float32)
    sensor = SimpleNamespace(data=SimpleNamespace(
        pos_w=SimpleNamespace(torch=torch.zeros((1, 3), dtype=torch.float64)),
        quat_w_world=SimpleNamespace(torch=torch.tensor(
            [[0.0, 0.0, np.sin(angle / 2), np.cos(angle / 2)]], dtype=torch.float64)),
        output={"rgb": None, "depth": None},
    ))
    monkeypatch.setattr(measurement, "_frames", lambda sensor: (rgb, depth))
    monkeypatch.setattr(measurement, "expected_pose",
                        lambda *args: SimpleNamespace(eye=(0.0, 0.0, 0.0)))
    monkeypatch.setattr(measurement, "expected_world_rotation", lambda *args: np.eye(3))
    entry = measurement.measure("view", sensor, None, None, [], SimpleNamespace(bind=bind))
    summary = {
        "views": {"view": entry}, "at_rest": {"view": entry},
        "tracking_error_max_mm": {"view": 0.0},
        "changing_frames": {"view": _changing([rgb[0]])},
        "centre_depth_by_phase": {"view": {}}, "steps": 1,
        "seconds": 0.1, "render_ms_per_frame": 1.0,
        "step_with_read_ms": 100.0, "cost": {},
    }
    _report(summary, ("view",))
    output = capsys.readouterr().out
    assert (bind or "world") in output
    assert entry["orientation_error_mrad"] == pytest.approx(0.5, abs=1e-6)
    assert "0.500 mrad" in output
    assert _failures({"view": entry}, {"view": 0.0}) == []
