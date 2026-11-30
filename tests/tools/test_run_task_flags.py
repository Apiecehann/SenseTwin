"""The run tool's argument surface: how an action source is named, and what it refuses before building a scene.

**Why this file exists.** `tools/run_task.py` has three ways to be told where actions come from - a controller name, a
policy checkpoint, or neither - and each of them decides something else: the run's mode, the name recorded in its
record, and whether the scripted expert's arm is used. Getting that resolution wrong is quiet, because every one of the
combinations still steps an environment. So the resolution and the refusals are pinned here, in the one place they can
be checked without a GPU: whether the run would have built a scene at all is the difference between a usage error and a
twenty-minute failure.

The same is true of the frame flags, which is why they are pinned here too: every mode writes a recording, whether that
recording *keeps the cameras' frames* is decided by the mode when nothing is said, and both ways of asking for frames
that cannot exist - an explicit ``--video`` on a task with no camera view, an environment the run does not have - are
refused by name rather than by a renderer's index error.

**A case that builds a run costs a run, so the runs are few and shared.** The camera-less collection is the file's only
run with no camera in it, and its frames, its contact force and its absent dependency seam are all read off that one
directory; the recording of every world's frames is the run that also says what it booted on. A flag that changes what
the run *does* - a refusal, a re-lens - still gets a run of its own, and everything answerable from a name, a plan or a
line is a case that builds nothing.

The refusals below happen *after* the run directory exists, deliberately: a refused run is still a run that happened,
and its record says what it was refused for.

**What lives where.** The paragraph above about the runs being few and shared is the cases in
`test_run_task_runs.py`, which are the ones that build a real scene; the trial plan, its waves and the lines it reports
are `test_run_task_trials.py`; what a recording keeps, with the line and the state groups it states, is
`test_run_task_recording.py`; and the shipped sheet and the temporary sheets every one of them is handed are
`_run_task_scene.py`.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

pytest.importorskip("isaaclab")

from runtime.trials import TrialError  # noqa: E402
from tools.run_task import (  # noqa: E402
    apply_camera_lens_flags,
    main,
    parse_camera_flag,
    trial_plan_for,
)

from _run_task_scene import SHEET, TASK, _no_camera_config  # noqa: E402


def test_a_camera_lens_flag_states_every_view_or_one_view() -> None:
    """One flag, two scopes, and the scope is written: ``MODE`` is every declared view, ``VIEW=MODE`` is that one.

    The two are the same statement one level apart, which is why they are one flag: a run whose wrist camera is a
    fisheye and whose scene camera is not is `wrist=fisheye_equidistant` and nothing else, and a run whose cameras are
    all fisheyes is `fisheye_equidistant`. Neither can express the other, and a value with no ``=`` is unambiguous
    because no projection mode and no angle contains one.
    """
    assert parse_camera_flag(None, "--camera-projection") == (None, {})
    assert parse_camera_flag(["fisheye_equidistant"], "--camera-projection") == ("fisheye_equidistant", {})
    assert parse_camera_flag(["wrist=fisheye_equidistant", "scene=perspective"], "--camera-projection") == (
        None,
        {"wrist": "fisheye_equidistant", "scene": "perspective"},
    )
    # The two scopes in one call, and the run-wide value is whatever the last unscoped use said.
    assert parse_camera_flag(["120", "wrist=200"], "--camera-fov") == ("120", {"wrist": "200"})

    for bad, fragment in (
        ([""], "empty value"),
        (["=200"], "names a view and a value"),
        (["wrist="], "names a view and a value"),
        (["wrist=200", "wrist=120"], "twice"),
    ):
        with pytest.raises(ValueError, match=fragment):
            parse_camera_flag(bad, "--camera-fov")


def test_the_camera_lens_flags_land_in_the_task_config_and_refuse_a_view_it_lacks() -> None:
    """Where a flag goes, and the one thing it can be wrong about: a view this task does not build.

    The config is built before the flags are applied, so the task's own `__post_init__` checks have already run and
    cannot see them — which is why the check is here, and why it is a usage error (exit 3) rather than a scene build
    that ends in a traceback twenty seconds later. **Both scopes land on the entries**: a `VIEW=` one on that entry alone
    and an unscoped one on every camera the run carries, which is what "this run's cameras are fisheyes" means — a camera
    entry states its whole mount, so a flag that wrote the block's fallback `projection`/`fov_deg` would leave every
    shipped camera drawing the lens its sheet states (`docs/02-tasks` §13). The entry a scoped flag says nothing about
    therefore keeps the lens its own statement carries, which is what stops a one-camera re-lens from redefining the
    other.
    """
    from tasks.cfg import SensorsCfg
    from tasks.config_file import load_task_config
    from tasks.move_cup.cfg import MoveCupCfg

    cfg = load_task_config(SHEET)  # the shipped sheet carries both mounts
    assert cfg.sensors.views == ("wrist", "scene"), "the shipped sheet's own cameras"
    wrist_entry = cfg.sensors.entry("wrist")

    apply_camera_lens_flags(cfg, cfg.sensors.views, projection=["wrist=fisheye_equidistant"], fov=["200"])
    assert cfg.sensors.projection is None and cfg.sensors.fov_deg is None, (
        "a flag is stated on the entries and not on the block, whose lens is only the fallback for an entry that states "
        "none"
    )
    assert cfg.sensors.entry("wrist").projection == "fisheye_equidistant", "the scoped projection is that camera's"
    assert cfg.sensors.entry("wrist").fov_deg == pytest.approx(200.0), "and the unscoped angle is every camera's"
    assert cfg.sensors.entry("scene").projection == "perspective", (
        "a view a scoped flag says nothing about keeps the lens its own entry states"
    )
    assert cfg.sensors.entry("scene").fov_deg == pytest.approx(200.0), (
        "while the unscoped angle reaches it, because 'this run's cameras' is every camera the run carries"
    )

    apply_camera_lens_flags(cfg, cfg.sensors.views, projection=["fisheye_equisolid"], fov=None)
    assert [entry.projection for entry in cfg.sensors.camera_entries()] == ["fisheye_equisolid"] * 2, (
        "... and an unscoped projection is every camera's, with each entry's own angle kept"
    )
    assert cfg.sensors.entry("wrist").fov_deg == pytest.approx(200.0), "the angle a flag did not mention is untouched"

    wrist_only = MoveCupCfg(sensors=SensorsCfg(entries=(wrist_entry,)))
    with pytest.raises(ValueError, match="never land"):
        apply_camera_lens_flags(wrist_only, wrist_only.sensors.views, projection=["scene=fisheye_equidistant"], fov=None)
    with pytest.raises(ValueError, match="field of view"):
        apply_camera_lens_flags(wrist_only, wrist_only.sensors.views, projection=None, fov=["soon"])


def test_an_action_source_is_named_exactly_one_way(tmp_path: Path) -> None:
    """A controller and a checkpoint together are refused by the parser, because "the model wins" is not a statement."""
    with pytest.raises(SystemExit) as caught:
        main(
            [
                "--controller",
                "zero",
                "--checkpoint",
                str(tmp_path / "policy.pt"),
                "--episodes",
                "1",
                "--run-root",
                str(tmp_path / "runs"),
            ]
        )

    assert caught.value.code == 2, "argparse refuses a mutually exclusive pair before anything is built"


def test_a_checkpoint_that_is_not_there_is_a_usage_error(tmp_path: Path) -> None:
    """A missing checkpoint costs a message rather than a scene build: the file is read before the simulation."""
    code = main(
        [
            "--checkpoint",
            str(tmp_path / "nowhere.pt"),
            "--episodes",
            "1",
            "--num-envs",
            "1",
            "--run-root",
            str(tmp_path / "runs"),
            "--tag",
            "missing",
        ]
    )

    assert code in (2, 3), "a missing checkpoint is refused by name rather than by a traceback"


def test_a_success_target_belongs_to_a_collection_and_the_numbers_have_to_reach(tmp_path: Path) -> None:
    """Two numbers can stop a run and only a collection may use both: an evaluation's width is its seeds."""
    plan = trial_plan_for("collect", seed=1000, episodes=200, successes=50)
    assert (plan.start_seed, plan.trials, plan.successes_wanted) == (1000, 200, 50)

    with pytest.raises(TrialError, match="is not a collection"):
        trial_plan_for("eval", seed=0, episodes=2, successes=1)
    with pytest.raises(TrialError, match="cannot come out of"):
        trial_plan_for("collect", seed=0, episodes=2, successes=3)

    code = main(["--mode", "eval", "--episodes", "2", "--successes", "1", "--run-root", str(tmp_path / "runs")])
    assert code == 3
    assert not (tmp_path / "runs").exists(), "the refusal is answerable from the arguments, before a run directory"


def test_a_camera_observation_of_a_view_the_task_lacks_is_refused_before_anything_is_built(tmp_path: Path) -> None:
    """``--camera-observe`` is answerable from the config and the arguments, so it costs a message and not a scene.

    The task is named by its own sheet, so `head` is a view a task that carries two cameras genuinely does not have;
    the group's shape comes from the cameras, so this is a config error like any other camera setting — and one that
    would otherwise surface as a traceback out of the environment's constructor, after ten seconds of scene build.
    """
    code = main(
        [
            "--task-config", str(SHEET),
            "--camera-observe", "head",
            "--episodes", "1",
            "--run-root", str(tmp_path / "runs"),
        ]
    )
    assert code == 3
    assert not (tmp_path / "runs").exists(), "the refusal happens before the run directory exists"


def test_frames_asked_for_from_a_task_with_no_camera_are_refused_by_name(tmp_path: Path) -> None:
    """A run that asked for frames of a task whose camera list is empty has nothing to record, and says so.

    The refusal names the block that would have had to state a camera, because "no frames" and "no sensor block" are
    different mistakes and only the second is one the sheet can fix.
    """
    config = _no_camera_config(tmp_path)
    code = main(
        [
            "--task-config",
            config,
            "--video",
            "--episodes",
            "1",
            "--run-root",
            str(tmp_path / "runs"),
            "--tag",
            "nocam",
        ]
    )

    assert code == 3
    run = next((tmp_path / "runs" / TASK).glob("*_nocam"))
    failure = json.loads((run / "summary.json").read_text(encoding="utf-8"))["error"]
    assert "no camera view" in failure and "sensors" in failure
    assert not (run / "recording.rrd").exists(), "a refused run records nothing at all"
    assert not (run / "config.json").exists(), "the refusal happens before the run writes its resolved config"


def test_an_unknown_diagnostic_is_a_usage_error(tmp_path: Path) -> None:
    """Answerable from the arguments, so it costs a message rather than a scene build."""
    code = main(
        [
            "--controller",
            "zero",
            "--episodes",
            "1",
            "--diagnostics",
            "torque",
            "--run-root",
            str(tmp_path / "runs"),
            "--tag",
            "torque",
        ]
    )
    assert code == 3


def test_a_dependency_failure_refuses_the_run_before_the_scene_is_built(tmp_path: Path) -> None:
    """`--deps-strict` is what CI asks for: a *warning* becomes a refusal, and the record says which one.

    The budget is stated rather than derived so that the finding is deterministic on any box: an impossible VRAM
    request is `OSL-VER-008`, which is a warning by policy and a failure under `--deps-strict`. The run is refused
    before the instance is applied, so there is a run directory and no resolved config in it.
    """
    code = main(
        [
            "--mode",
            "smoke",
            "--controller",
            "zero",
            "--num-envs",
            "1",
            "--episodes",
            "1",
            "--max-steps",
            "4",
            "--deps",
            "check",
            "--deps-strict",
            "--deps-vram",
            "999999",
            "--run-root",
            str(tmp_path / "runs"),
            "--tag",
            "strict",
        ]
    )

    assert code == 1
    run = next((tmp_path / "runs" / TASK).glob("*_strict"))
    failure = json.loads((run / "summary.json").read_text(encoding="utf-8"))["error"]
    assert "OSL-VER-008" in failure
    payload = json.loads((run / "deps.json").read_text(encoding="utf-8"))
    assert payload["strict"] is True and payload["ok"] is False
    assert payload["results"][0]["severity"] == "FAIL"
    vram = next(result for result in payload["results"] if result["code"] == "OSL-VER-008")
    assert "999999" in vram["title"]
    assert not (run / "config.json").exists(), "the refusal happens before the resolved config is written"


def test_the_dependency_flags_are_a_closed_set() -> None:
    """An unknown `--deps` value is a usage error, which is what a typo deserves rather than a skipped check."""
    with pytest.raises(SystemExit) as caught:
        main(["--deps", "maybe", "--episodes", "1"])
    assert caught.value.code == 2


def test_a_video_environment_the_run_does_not_have_is_refused_by_name(tmp_path: Path) -> None:
    """The recording keeps one world's frames, so an index past the run's width is a usage error and not an index error.

    Frames are on by default for ``collect``, which is the case that would otherwise reach the renderer: the environment
    index is checked before the scene is built, so this costs a message rather than fifteen seconds.
    """
    from tasks.env import TaskEnv

    preceding = TaskEnv.available_capabilities
    code = main(
        [
            "--task",
            TASK,
            "--mode",
            "collect",
            "--num-envs",
            "2",
            "--video-env",
            "4",
            "--episodes",
            "1",
            "--run-root",
            str(tmp_path / "runs"),
            "--tag",
            "envout",
        ]
    )

    assert code == 3
    run = next((tmp_path / "runs" / TASK).glob("*_envout"))
    failure = json.loads((run / "summary.json").read_text(encoding="utf-8"))["error"]
    assert "--video-env 4" in failure and "2 environment(s)" in failure
    assert not (run / "recording.rrd").exists()
    published = json.loads((run / "deps.json").read_text(encoding="utf-8"))["capabilities"]
    assert "camera.rgb" not in published, "this refused run actually booted the state-only profile"
    assert TaskEnv.available_capabilities is preceding, "a refused run cannot restrict the next camera task"
