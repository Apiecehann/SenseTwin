"""The three stages in one test: collect a dataset, train on it, evaluate the checkpoint.

`tests/tools/test_train_task.py` pins the training tool against a synthetic dataset and `tests/tools/test_run_task_flags.py`
pins the run tool's argument surface. This pins what neither can: that the three stages are one pipeline on a **real
scene**. A `--export` run records the robot's state, the commanded target and the task's own observation; the training
tool reads that file back through `export.readers`, selects the observation by name, and writes a checkpoint whose
identity records the spec hash the collector wrote; and `--checkpoint` loads that checkpoint onto the same task, refuses
it if the spec hash or the group list disagrees, and drives the environment with it.

Two claims are worth the minute of scene building:

* **the dimensions close the loop** - the columns the model was trained on are the ones the environment hands it, at 17
  channels from the `policy` group, and the chunk it answers is accepted by the action manager unchanged;
* **the identity gate is real** - the checkpoint carries the collector's spec hash, so the same weights are refused by a
  task whose MDP, observation terms or success predicate differ, which is the one failure no shape check would catch;
* **the recording is one frame per control step** - the evaluation writes what the model saw, at the task's own
  resolution and in the task's own views, and its frame count is the run's own step count: a recording that silently
  skipped or repeated a frame would look right and be a lie. The recording is then *read back* here, because that read
  is what the conversion into a dataset will do to it.

It is marked `slow` and skips itself without a CUDA device or a populated asset cache, because it builds real Newton
scenes. Deliberately not exercised: whether the policy *succeeds*. Two episodes of a random controller are not
demonstrations of anything, and a success rate from them would be a number attributed to a policy that had nothing to
learn from.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
wp = pytest.importorskip("warp")
pytest.importorskip("isaaclab")

from assets.cache import CacheStatus, verify_asset  # noqa: E402
from assets.manifest import get_spec  # noqa: E402
from export import read_dataset  # noqa: E402
from recording import read_recording  # noqa: E402

pytestmark = pytest.mark.slow

_TASK_ID = "OSL-MoveCup-Franka-Warp-v0"
_OBSERVATION_CHANNELS = 17
_STATE_CHANNELS = 42
_ACTION_CHANNELS = 8

SHEET = Path(__file__).resolve().parents[2] / "examples" / "configs" / "move-cup.yml"
"""The shipped sheet: where the two measured mounts are stated, and where this test's config gets its sensors."""


def _short_config(tmp_path: Path) -> Path:
    """Writes the one-second config this test runs, with the **shipped sheet's own sensor block**.

    A task config is self-contained and this task carries no camera of its own, so a sheet that declares no sensor
    declares none: no camera to record, and no contact sensor for the privileged observation group to read — which is
    what this test found when its config was two lines of YAML (`docs/02-tasks` §13). The sensor block is therefore
    **copied from the sheet that states the measured pair** rather than restated here, so those numbers stay in one home;
    only the episode is this test's own, because two whole episodes of a scene build have to fit in a second.
    """
    import yaml

    from tasks.config_file import read_task_config

    settings = read_task_config(SHEET).settings
    path = tmp_path / "short.yml"
    path.write_text(
        yaml.safe_dump(
            {"task": _TASK_ID, "episode": {"length_s": 1.0}, "sensors": settings["sensors"]},
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    return path


def _require_cuda_and_assets() -> None:
    """Skips the test unless a CUDA device and the robot asset set are available."""
    if not wp.get_cuda_devices():
        pytest.skip("needs a CUDA device")
    spec = get_spec("franka_panda")
    status, _ = verify_asset(spec)
    if status is not CacheStatus.COMPLETE:
        pytest.skip(f"asset set {spec.name} is {status.value}; run: python -m assets fetch {spec.name}")


def _only_run(root: Path, tag: str) -> Path:
    """Returns the single run directory the stage wrote.

    Args:
        root: The run root both stages were given.
        tag: The tag that stage was run with.

    Returns:
        The run directory.
    """
    matches = list((root / _TASK_ID).glob(f"*_{tag}"))
    assert len(matches) == 1, f"expected one {tag} run, found {matches}"
    return matches[0]


def test_a_dataset_is_collected_trained_on_and_evaluated(tmp_path: Path) -> None:
    """Two environments, two one-second episodes, through all three tools."""
    _require_cuda_and_assets()

    from policy import load_checkpoint, load_policy
    from policy.checkpoint import CheckpointMismatch
    from export import read_manifest
    from tools.run_task import main as run_task
    from tools.train_task import main as train_task

    config = _short_config(tmp_path)
    root = tmp_path / "runs"

    # ---- collect --------------------------------------------------------------------------------------------------
    assert (
        run_task(
            [
                "--task-config",
                str(config),
                "--mode",
                "collect",
                "--controller",
                "random",
                "--num-envs",
                "2",
                "--episodes",
                "2",
                "--seed",
                "5",
                "--run-root",
                str(root),
                "--tag",
                "collect",
                "--export",
                "hdf5",
                # The same episodes in the one format that carries pictures: a dataset's episodes come from every
                # environment, so a video for each of them needs every world's frames (`--video-env all`).
                "--export",
                "lerobot",
                "--video-env",
                "all",
                "--export-space",
                "joint",
                "--export-representation",
                "absolute",
            ]
        )
        == 0
    )
    collected = _only_run(root, "collect")
    index = json.loads((collected / "datasets.json").read_text(encoding="utf-8"))["datasets"]
    by_format = {entry["format"]: entry for entry in index}
    assert set(by_format) == {"hdf5", "lerobot"} and not any("error" in entry for entry in index)
    entry = by_format["hdf5"]
    assert entry["state_dim"] == _STATE_CHANNELS, (
        "the robot's nine channels and every state group the task declares: the policy group's seventeen and the "
        "privileged group's sixteen"
    )
    assert entry["action_dim"] == _ACTION_CHANNELS
    assert entry["channel_names"]["observation.state"][-1] == "privileged.gripper_contact_forces.1", (
        "the recording carries the task's own surface, in the order the task declares its groups"
    )
    assert entry["videos"] == ["wrist", "scene"], "HDF5 carries the pictures too, byte for byte (docs/10-export §5)"
    dataset_dir = collected / "datasets" / "joint-absolute" / "hdf5"
    collected_recording = read_recording(collected / "recording.rrd")
    assert collected_recording.frame_envs == 2 and collected_recording.views == ("wrist", "scene"), (
        "a collection keeps every world's frames, which is what gives each of its episodes a video"
    )
    # The HDF5 copy holds the renderer's own bytes, so its pictures are the recording's frames exactly and not a codec's
    # impression of them (`export.writers.hdf5`). The LeRobot copy below is the lossy one, deliberately. The views come
    # back in the order the group's keys are read, which is alphabetical, so what is asserted is the set.
    exact = read_dataset(dataset_dir)
    assert sorted(exact.videos) == ["scene", "wrist"]
    for row in exact.rows:
        assert row.video is not None and row.video["wrist"].shape[0] == row.length
        assert row.video["wrist"].dtype == np.uint8

    # ---- what the run saw, in the dataset that can hold it --------------------------------------------------------
    assert by_format["lerobot"]["videos"] == ["wrist", "scene"]
    lerobot_dir = collected / "datasets" / "joint-absolute" / "lerobot"
    info = json.loads((lerobot_dir / "meta" / "info.json").read_text(encoding="utf-8"))
    assert info["total_videos"] == 2 * 2, "one video per view per episode"
    assert info["features"]["observation.images.wrist"]["video_info"]["video.fps"] == 30.0
    seen = read_dataset(lerobot_dir)
    assert seen.videos == ("scene", "wrist") and seen.num_videos == 4
    for row in seen.rows:
        assert row.video is not None and row.video["wrist"].shape[0] == row.length
        assert row.video["wrist"].shape[1:] == (270, 480, 3), "the reference tier's resolution, from the frames"
        assert row.video["wrist"].dtype == np.uint8
    # The numbers are the same in both copies, which is what makes the videos an addition rather than a copy.
    assert row.length > 1 and np.array_equal(seen.rows[0].state, read_dataset(dataset_dir).rows[0].state)

    # ---- train ----------------------------------------------------------------------------------------------------
    # On the **LeRobot** copy, which is the format LeRobot's own readers expect and the one that carries the videos:
    # what the training path consumes is checked where it differs most from the HDF5 copy, and a state-only model must
    # read past the frames rather than choke on them.
    assert (
        train_task(
            [
                "--dataset",
                str(lerobot_dir),
                "--epochs",
                "2",
                "--batch-size",
                "8",
                "--chunk",
                "8",
                "--hidden-dim",
                "32",
                "--dim-feedforward",
                "64",
                "--enc-layers",
                "1",
                "--dec-layers",
                "1",
                "--nheads",
                "4",
                "--latent-dim",
                "8",
                "--device",
                "cpu",
                "--validation-fraction",
                "0.5",
                "--run-root",
                str(root),
                "--tag",
                "train",
            ]
        )
        == 0
    )
    trained = _only_run(root, "train")
    checkpoint = trained / "policy.pt"
    payload = load_checkpoint(checkpoint)
    identity = payload["identity"]
    # The collector's spec hash reaches the checkpoint through the dataset's own manifest, which is the link the three
    # stages share: `spec.json` carries the task's manifest and not its hash, and the hash is a property of the spec
    # the *recording* was made against.
    spec_hash = read_manifest(dataset_dir)["source"]["spec_hash"]
    assert spec_hash, "the collector records the spec hash it recorded against"
    assert identity["spec_hash"] == spec_hash, "the checkpoint records the collector's own task spec hash"
    assert payload["dataset"]["source"]["spec_hash"] == spec_hash, "and the dataset it came from does too"
    assert identity["task_id"] == _TASK_ID
    assert identity["groups"] == ["policy"]
    assert len(identity["observation_names"]) == _OBSERVATION_CHANNELS
    assert all(name.startswith("policy.") for name in identity["observation_names"]), (
        "a model on this task reads the task's own observation group, not the robot's state"
    )
    policy = load_policy(checkpoint, spec_hash=spec_hash, groups=("policy",))
    assert policy.config.observation_dim == _OBSERVATION_CHANNELS
    assert policy.config.action_dim == _ACTION_CHANNELS
    assert policy.chunk_size == 8

    # ---- evaluate -------------------------------------------------------------------------------------------------
    assert (
        run_task(
            [
                "--checkpoint",
                str(checkpoint),
                "--task-config",
                str(config),
                "--num-envs",
                "2",
                "--episodes",
                "2",
                "--seed",
                "5",
                "--run-root",
                str(root),
                "--tag",
                "evaluate",
                # What the model saw and what it intended, kept in the run's own recording: an evaluation records its
                # cameras' frames and its diagnostics without being asked, and this is the one run in the suite that
                # pays for a rendered frame. `--video` is explicit only to be explicit — a checkpoint already makes the
                # mode `eval`, which is what those two defaults follow.
                "--video",
            ]
        )
        == 0
    )
    evaluated = _only_run(root, "evaluate")
    run_info = json.loads((evaluated / "run.json").read_text(encoding="utf-8"))
    assert run_info["mode"] == "eval", "a checkpoint names its own action source, and only an evaluation loads one"
    assert run_info["controller"] == "model"
    assert run_info["checkpoint"] == str(checkpoint)
    written = json.loads((evaluated / "policy.json").read_text(encoding="utf-8"))
    assert written["identity"] == identity, "the evaluation's record carries the checkpoint's own identity"
    summary = json.loads((evaluated / "summary.json").read_text(encoding="utf-8"))
    assert summary["episodes"] >= 2
    assert summary["controller"] == "model"

    # ---- what the model saw ---------------------------------------------------------------------------------------
    manifest = json.loads((evaluated / "recording.json").read_text(encoding="utf-8"))
    assert manifest["views"] == ["wrist", "scene"], "the recording is the task config's own views"
    assert manifest["frames"] == summary["steps"] * 2, "one frame per view per control step, and the run counted the steps"
    assert manifest["rows"] == summary["steps"], "one row per control step"
    assert manifest["fps"] == 30.0 and manifest["env_index"] == 0
    assert manifest["frame_encoding"] == "jpeg"
    assert manifest["bytes"] > 0 and (evaluated / "recording.rrd").exists()
    assert run_info["recording"]["views"] == ["wrist", "scene"], "the run's identity says what it recorded"

    # The file says what it holds, and every channel it promises is in it: this is the read the conversion will do, so
    # it is the check that a collection's recording is usable rather than merely present.
    recording = read_recording(evaluated / "recording.rrd")
    assert recording.rows == summary["steps"]
    assert recording.num_envs == 2
    assert recording.views == ("wrist", "scene")
    assert recording.frame_size("wrist") == (270, 480), "the reference tier's resolution, from the frame itself"
    assert set(recording.channels) >= {
        "robot/state/joint_position",
        "robot/state/gripper_position",
        "robot/state/ee_pose",
        "robot/action/joint_targets",
        "robot/action/gripper",
        "robot/action/ee_pose",
    }
    assert recording.channel("robot/action/ee_pose").shape == (summary["steps"], 2, 7)
    assert len(recording.events) >= 2 and all(event.length > 1 for event in recording.events)
    assert recording.frame("wrist", 0)[:2].tobytes()  # a frame that decodes

    # ---- what it intended, and where it looked ----------------------------------------------------------------
    # The three diagnostics an evaluation reads by default: the force comes from the scene's contact sensors, the plan
    # and the attention from the model's own decoder. All are of the same steps as the states, which is what makes them
    # usable together.
    assert run_info["recording"]["diagnostics"] == ["force", "plan", "attention"]
    force = recording.channel("diagnostics/force/jaw")
    assert force.shape == (summary["steps"], 2, 2), "one row per step, two jaws, two environments"
    assert (force >= 0.0).all(), "a magnitude"
    # And it is *zero*, every step of every environment: this policy never touches the cup, which is the same finding as
    # its 0 successes and the object covering at most 2.4 % of a frame (`docs/07-visualization` §8). A contact channel
    # that read non-zero here would be the sensor misreporting rather than a grasp.
    assert float(force.max()) == 0.0, "a policy that never reaches the cup puts no force on the jaws"
    hand = recording.channel("diagnostics/force/hand")
    assert hand.shape == (summary["steps"], 2, 1) and float(hand.max()) == 0.0
    plan = recording.diagnostic("diagnostics/plan/action")
    cursor = recording.diagnostic("diagnostics/plan/cursor")
    assert plan.shape == (summary["steps"], policy.chunk_size * _ACTION_CHANNELS)
    assert cursor.shape == (summary["steps"], 1)
    steps_in_chunk = cursor[:, 0].astype(int)
    assert steps_in_chunk.min() == 0, "the first step of a chunk is a step whose action came from a fresh plan"
    assert steps_in_chunk.max() < policy.chunk_size, "the cursor counts control steps inside one chunk"
    advanced = np.diff(steps_in_chunk)
    assert set(np.unique(advanced)) <= {1, -(policy.chunk_size - 1)}, (
        "inside a chunk the step advances by one, and at a replan it wraps back to the first"
    )
    assert (advanced == -(policy.chunk_size - 1)).sum() >= 1, "the model is asked again at least once"
    # A state-only ACT's memory is the CVAE's latent and the projected observation, so its attention is a split of one
    # between two groups — recorded from a real decoder, on a real evaluation, at every step.
    attention = recording.diagnostic("diagnostics/attention/share")
    assert attention.shape == (summary["steps"], 2)
    assert recording.schema.channel_by_path("diagnostics/attention/share").names == ("latent", "observation")
    assert (attention >= 0.0).all()
    np.testing.assert_allclose(attention.sum(axis=1), 1.0, atol=1e-4)
    assert (attention[:, 0] != attention[:, 1]).any(), "the split is a measurement and not a constant"

    # ---- the gate -------------------------------------------------------------------------------------------------
    with pytest.raises(CheckpointMismatch) as refused:
        load_policy(checkpoint, spec_hash="0000000000000000", groups=("policy",))
    assert "spec_hash" in str(refused.value)
