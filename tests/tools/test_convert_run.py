"""The conversion tool: a recording into datasets, with no simulator anywhere in the path.

What this pins is that the *tool* and the *run* produce the same dataset. The run writes its datasets out of its own
recording as it finishes, this writes them out of the same file afterwards, and the two must agree down to the
provenance a checkpoint gates on — otherwise "convert it again later" would mean "convert it into something else".

The recording is built here out of the recorder rather than a scene: the export layers are numpy, the recording is a
file, and a conversion needs neither a GPU nor an asset cache.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("rerun")

from export import ActionRepresentation, ActionSpace, read_manifest  # noqa: E402
from export.episode import ArmSpec, RobotSpec  # noqa: E402
from export.record import BatchStep  # noqa: E402
from export.writers import write_dataset  # noqa: E402
from export.readers.recording import dataset_of  # noqa: E402
from recording import EpisodeEvent, RunRecorder, read_recording  # noqa: E402
from tools.convert_run import SUBDIR, convert, main  # noqa: E402

ENVS, JOINTS = 2, 2
STEPS, LENGTH = 4, 3


def _robot() -> RobotSpec:
    return RobotSpec(
        name="test",
        arms=(
            ArmSpec(
                name="arm",
                joint_names=("j0", "j1"),
                gripper_joint_names=("f0",),
                gripper_command_names=("g",),
                ee_body="hand",
            ),
        ),
    )


def _step(step: int, *, ee: bool = True) -> BatchStep:
    return BatchStep(
        env_ids=np.arange(ENVS, dtype=np.int64),
        joint_position=np.arange(ENVS * JOINTS, dtype=np.float32).reshape(ENVS, JOINTS) + step * 0.25,
        gripper_position=np.full((ENVS, 1), step * 0.5, dtype=np.float32),
        action_joint=np.arange(ENVS * JOINTS, dtype=np.float32).reshape(ENVS, JOINTS) - step * 0.125,
        action_gripper=np.full((ENVS, 1), 1.0, dtype=np.float32),
        ee_state=np.arange(ENVS * 7, dtype=np.float32).reshape(ENVS, 1, 7) + step if ee else None,
        ee_action=np.arange(ENVS * 7, dtype=np.float32).reshape(ENVS, 1, 7) - step if ee else None,
    )


def _recording(root: Path, *, annotated: bool = True, ee: bool = True) -> Path:
    recorder = RunRecorder(
        root / "recording.rrd",
        robot=_robot(),
        fps=30.0,
        num_envs=ENVS,
        task="unit",
        record_ee=ee,
        identity={"run_id": "unit", "task_id": "unit-task", "controller": "zero"},
    )
    if annotated:
        recorder.annotate({"spec_hash": "abc123", "observation_groups": [], "run": "unit-run"})
    for step in range(STEPS):
        recorder.log_row(_step(step, ee=ee))
        if step == LENGTH - 1:
            recorder.log_episodes([EpisodeEvent(env_id=0, index=0, length=LENGTH, success=True, extra={"steps": 3})])
    recorder.close()
    return root / "recording.rrd"


def test_the_tool_and_the_run_produce_the_same_dataset(tmp_path: Path) -> None:
    """A re-conversion is not a second opinion: the manifest a checkpoint gates on has to come out identical."""
    path = _recording(tmp_path)
    from_the_tool = convert(path, spaces=[ActionSpace.JOINT], representations=[ActionRepresentation.ABSOLUTE],
                            formats=["hdf5"], out=tmp_path / "again")
    assert len(from_the_tool["datasets"]) == 1 and "error" not in from_the_tool["datasets"][0]

    # What the run would have written: one read of the file, one projection, one writer - the same three calls.
    dataset = dataset_of(read_recording(path), ActionSpace.JOINT, ActionRepresentation.ABSOLUTE)
    write_dataset(dataset, tmp_path / "datasets" / "joint-absolute" / "hdf5", "hdf5")

    assert read_manifest(tmp_path / "again" / "joint-absolute" / "hdf5") == read_manifest(
        tmp_path / "datasets" / "joint-absolute" / "hdf5"
    )


def test_the_provenance_is_the_recording_s_own(tmp_path: Path) -> None:
    """Which is what makes the two conversions above identical, and what a checkpoint gates on."""
    source = _recording(tmp_path)
    index = convert(source, spaces=[ActionSpace.JOINT], representations=[ActionRepresentation.ABSOLUTE],
                    formats=["hdf5"], out=tmp_path / "out")
    manifest = read_manifest(tmp_path / "out" / "joint-absolute" / "hdf5")
    assert manifest["source"]["spec_hash"] == "abc123"
    assert manifest["source"]["task_id"] == "unit-task"
    assert manifest["source"]["run"] == "unit-run"
    assert manifest["source"]["recording"] == "recording.rrd"
    assert manifest["source"]["rows"] == STEPS and manifest["source"]["episodes"] == 1
    assert manifest["source"]["orphan_rows"] == ENVS * STEPS - LENGTH
    assert index["rows"] == STEPS and index["episodes"] == 1


def test_every_combination_is_written_under_its_own_name(tmp_path: Path) -> None:
    source = _recording(tmp_path)
    index = convert(
        source,
        spaces=[ActionSpace.JOINT, ActionSpace.EE],
        representations=[ActionRepresentation.ABSOLUTE, ActionRepresentation.RELATIVE],
        formats=["hdf5", "zarr"],
        chunk_size=2,
        out=tmp_path / "out",
    )
    written = [entry for entry in index["datasets"] if "error" not in entry]
    assert len(written) == 8, "2 spaces x 2 representations x 2 formats"
    for entry in written:
        # The index's paths are relative to the directory the conversion root sits in, which is what `datasets.json`
        # holds too, so a reader that knows the run directory knows every dataset in it.
        assert (tmp_path / entry["path"]).exists()
    assert all(entry["chunk_size"] == 2 for entry in written)


def test_a_recording_whose_task_was_never_annotated_still_converts(tmp_path: Path) -> None:
    """A file from before the annotation existed, or one whose run died early: the dataset says less and is still usable."""
    source = _recording(tmp_path, annotated=False)
    convert(source, spaces=[ActionSpace.JOINT], representations=[ActionRepresentation.ABSOLUTE],
            formats=["hdf5"], out=tmp_path / "out")
    manifest = read_manifest(tmp_path / "out" / "joint-absolute" / "hdf5")
    assert "spec_hash" not in manifest["source"]
    assert manifest["source"]["task_id"] == "unit-task"


def test_the_tool_defaults_to_hdf5_joint_absolute_beside_the_recording(tmp_path: Path) -> None:
    _recording(tmp_path)
    assert main([str(tmp_path)]) == 0
    assert (tmp_path / SUBDIR / "joint-absolute" / "hdf5" / "test.h5").exists()


def test_the_tool_reports_a_path_that_is_not_a_recording(tmp_path: Path, capsys) -> None:
    assert main([str(tmp_path / "nothing.rrd")]) == 3
    assert "no recording at" in capsys.readouterr().err


def test_a_space_a_recording_cannot_answer_is_refused_by_name(tmp_path: Path) -> None:
    """A recording without tool poses cannot make an End-Effector dataset, and says so instead of approximating it."""
    source = _recording(tmp_path, ee=False)
    index = convert(
        source,
        spaces=[ActionSpace.JOINT, ActionSpace.EE],
        representations=[ActionRepresentation.ABSOLUTE],
        formats=["hdf5"],
        out=tmp_path / "out",
    )
    refused = [entry for entry in index["datasets"] if "error" in entry]
    assert len(refused) == 1 and refused[0]["space"] == "ee"
    assert "forward kinematics" in refused[0]["error"]
    assert (tmp_path / "out" / "joint-absolute" / "hdf5").exists(), "the combination that can be built still is"


def test_the_index_is_json_able(tmp_path: Path) -> None:
    """It is what `datasets.json` would hold, so it has to survive a write."""
    source = _recording(tmp_path)
    index = convert(source, spaces=[ActionSpace.JOINT], representations=[ActionRepresentation.ABSOLUTE],
                    formats=["hdf5"], out=tmp_path / "out")
    assert json.loads(json.dumps(index)) == index
