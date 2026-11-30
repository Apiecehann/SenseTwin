"""The runs that build a scene: the camera-less collection, every world's frames and the lens a run drew through.

`tests/tools/test_run_task_flags.py` pins what the run tool refuses before a scene exists; the cases here are the runs
that build one, and each reads its own run directory rather than a fixture - which is what keeps the scenes few and
lets one of them answer three questions about what it wrote.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

pytest.importorskip("isaaclab")

from tools.run_task import main  # noqa: E402

from _run_task_scene import SHEET, TASK, _no_camera_config, _short_config  # noqa: E402


def test_a_collection_of_a_task_with_no_camera_is_not_refused(tmp_path: Path) -> None:
    """One collection of the camera-less sheet: not refused, its contact force recorded, and built without the seam.

    The frames default on for a collection, but a task with no camera is a task and not a usage error: the recording is
    still written - it is what a run is - and it holds no frames, which its own manifest says. The contact sensors the
    sheet declares survive, because they are the controller's grip check rather than a picture, and `--diagnostics
    force` is what turns that grip into a channel of the recording like any other, at the same steps, which a dataset
    is built without. The run is also handed `--deps off`, the one way to build a run directory without the seam: the
    file is simply absent, which is what makes "was this run checked?" answerable by listing a directory - and it is
    why the default is `auto` rather than `off`. One run answers all three because all three are about *what this
    collection wrote*, and the seam changes nothing about a scene with no camera in it.

    A diagnostic is scoped to the environment the frames are of (`env_index`) while its channel holds every one of
    them, which is why reading it as one world's is refused rather than silently sliced.
    """
    config = _no_camera_config(tmp_path)
    code = main(
        [
            "--task-config",
            config,
            "--mode",
            "collect",
            "--controller",
            "zero",
            "--num-envs",
            "2",
            "--episodes",
            "2",
            "--diagnostics",
            "force",
            "--deps",
            "off",
            "--run-root",
            str(tmp_path / "runs"),
            "--tag",
            "nocam-collect",
        ]
    )

    assert code == 0
    run = next((tmp_path / "runs" / TASK).glob("*_nocam-collect"))
    manifest = json.loads((run / "recording.json").read_text(encoding="utf-8"))
    assert manifest["frames"] == 0
    assert manifest["views"] == []
    assert manifest["env_index"] == 0, "an environment index nothing uses is still one the run was opened with"
    assert not (run / "deps.json").exists(), "`--deps off` is a run directory with no seam in it, and nothing else is"

    assert "diagnostics/force/jaw" in manifest["channels"]
    assert "diagnostics/force/hand" in manifest["channels"]

    from recording import RecordingError, read_recording

    recording = read_recording(run / "recording.rrd")
    assert recording.rows == manifest["rows"]
    jaw = recording.channel("diagnostics/force/jaw")
    assert jaw.shape == (manifest["rows"], 2, 2), "one row per step, two jaws, two environments"
    assert (jaw >= 0.0).all(), "a magnitude, so it cannot be negative"
    with pytest.raises(RecordingError, match="carries a value for every environment"):
        recording.diagnostic("diagnostics/force/jaw")
    assert set(recording.diagnostics) == {"diagnostics/force/jaw", "diagnostics/force/hand"}


def test_a_plan_under_a_controller_that_does_not_predict_is_refused_by_name(tmp_path: Path) -> None:
    """Refused before the loop, because a channel of zeros is indistinguishable from a measurement of zero.

    The run is handed the shipped sheet, because the refusal is made where the recording's schema is written and that
    is *after* the scene exists: a sheet-less run cannot take a step, let alone be refused one.
    """
    code = main(
        [
            "--task-config",
            _short_config(tmp_path),
            "--mode",
            "smoke",
            "--controller",
            "zero",
            "--num-envs",
            "2",
            "--episodes",
            "2",
            "--diagnostics",
            "plan",
            "--run-root",
            str(tmp_path / "runs"),
            "--tag",
            "noplan",
        ]
    )

    assert code == 3
    run = next((tmp_path / "runs" / TASK).glob("*_noplan"))
    failure = json.loads((run / "summary.json").read_text(encoding="utf-8"))["error"]
    assert "needs a controller that predicts a chunk" in failure
    assert not (run / "recording.rrd").exists(), "a refused run records nothing"


def test_a_run_can_record_every_world_s_frames(tmp_path: Path) -> None:
    """One entity per world, one frame per world per step, and the single-world path left unused.

    This is also the run that boots with the seam *asked*: `--deps check` changes nothing about the loop, and `deps.json`
    is the first question a failure raises and the one a run directory otherwise cannot answer. The camera capability
    it records is the *sheet's* statement, not the class's: a task class carries no sensor (`docs/02-tasks` §13), so a
    run records `camera.rgb` because the sheet it names declares the two views - which is why the deps record is read
    here rather than off a run of a sheet with no camera in it.
    """
    code = main(
        [
            "--task-config",
            _short_config(tmp_path),
            "--controller",
            "zero",
            "--num-envs",
            "2",
            "--episodes",
            "2",
            "--video",
            "--video-env",
            "all",
            "--deps",
            "check",
            "--run-root",
            str(tmp_path / "runs"),
            "--tag",
            "allworlds",
        ]
    )

    assert code == 0
    run = next((tmp_path / "runs" / TASK).glob("*_allworlds"))
    run_info = json.loads((run / "run.json").read_text(encoding="utf-8"))
    assert run_info["recording"]["frame_envs"] == 2
    manifest = json.loads((run / "recording.json").read_text(encoding="utf-8"))
    assert manifest["frame_envs"] == 2
    assert manifest["frames"] == 2 * 2 * manifest["rows"], "two views x two worlds x every row"

    from recording import read_recording

    recording = read_recording(run / "recording.rrd")
    assert recording.frame_envs == 2
    assert "cameras/wrist/env_0/image" in recording.entities
    assert "cameras/wrist/env_1/image" in recording.entities
    assert "cameras/wrist/image" not in recording.entities
    assert recording.frame("wrist", 0, 0).shape == recording.frame("wrist", 0, 1).shape

    # The lens each view was drawn through, read off the mounts the task sheet states — so a recording of a *different*
    # projection could not be mistaken for this one, and a reprojection of these frames has the projection to undo. It
    # is the sheet's own numbers, which is what makes the file's claim checkable against the task config rather than
    # against whatever the tool happened to pass.
    from tasks.config_file import load_task_config

    mounts = {mount.name: mount for mount in load_task_config(SHEET).sensors.resolved_mounts()}

    for view in ("wrist", "scene"):
        assert manifest["lenses"][view] == mounts[view].lens.to_dict()
        assert recording.schema.camera(view).lens == mounts[view].lens.to_dict()
    assert recording.schema.camera("wrist").lens["mode"] == "perspective"
    assert recording.schema.camera("wrist").lens["distortion"]["radial"] == [0.0, 0.0, 0.0]

    # What the run booted on, out of the same directory the frames are in: `--deps check` judges and records, and
    # `--deps-strict` is what turns a warning into a refusal (the case below), so nothing here can be why this run ended.
    payload = json.loads((run / "deps.json").read_text(encoding="utf-8"))
    assert payload["counts"]["fail"] == 0
    assert payload["counts"]["evaluated"] == len(payload["evaluated"]) == len(payload["codes"]) == 9
    assert payload["plan"]["empty"] is True, "nothing was missing, so nothing was planned"
    assert "newton.mjwarp" in payload["capabilities"]
    assert "camera.rgb" in payload["capabilities"], "this task declares two camera views"
    assert payload["facts"]["gpu"].startswith("NVIDIA")
    assert payload["facts"]["versions"]["newton"] is not None


def test_a_run_can_be_drawn_through_another_projection_and_the_recording_says_so(tmp_path: Path) -> None:
    """The re-lensing flags reach the run, and the file states the lens its frames were actually drawn through.

    This is the end of the line the ray grid starts: a projection named on the command line lands on the sensor entry,
    the config re-lenses that mount (`hardware.sensors.camera.camera_mounts`), the environment installs those rays into
    the renderer, and the recording's manifest carries the lens. The assertion is on the *manifest* rather than on the
    flag, because the flag being accepted is worth nothing if the frames and the file disagree.

    The flag names the camera, and that is the scope the shipped sheet leaves open: an entry states its own
    `projection`/`fov_deg` and wins **field by field** over the run-wide statement, because a mount the sheet measured
    must not be re-drawn by a run-wide default (`tests/hardware/test_camera_lens_override.py` pins that precedence). So "this
    run's cameras are fisheyes" is spelled by naming both of them, which is also the form that keeps the two views'
    lenses independent.
    """
    code = main(
        [
            "--task-config",
            _short_config(tmp_path),
            "--controller",
            "zero",
            "--num-envs",
            "1",
            "--episodes",
            "1",
            "--video",
            "--camera-projection",
            "wrist=fisheye_equidistant",
            "--camera-projection",
            "scene=fisheye_equidistant",
            "--camera-fov",
            "wrist=200",
            "--camera-fov",
            "scene=200",
            "--run-root",
            str(tmp_path / "runs"),
            "--tag",
            "wide",
        ]
    )

    assert code == 0
    run = next((tmp_path / "runs" / TASK).glob("*_wide"))
    manifest = json.loads((run / "recording.json").read_text(encoding="utf-8"))

    from hardware.sensors.lens import LensModel

    for view in ("wrist", "scene"):
        lens = LensModel.from_dict(manifest["lenses"][view])
        assert lens.mode == "fisheye_equidistant", "the recording declares the lens the run drew through"
        assert lens.horizontal_fov_deg == pytest.approx(200.0, abs=1e-3)
        assert (lens.width, lens.height) == (480, 270)
    # And it is the *run's* lens and not the sheet's: the recording's statement differs from the mount the sheet
    # declares, which is what makes "these frames were drawn through this" checkable rather than the default.
    from tasks.config_file import load_task_config

    shipped = {mount.name: mount for mount in load_task_config(SHEET).sensors.resolved_mounts()}
    assert manifest["lenses"]["wrist"] != shipped["wrist"].lens.to_dict()
