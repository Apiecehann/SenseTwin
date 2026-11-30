"""The run diagnostic: how far a recorded run got, read out of the observation columns.

**Why this file exists.** A closed-loop result of `success=False` says a run missed the predicate and nothing about how
it missed it, and the difference between "arrived and left", "never touched the object" and "never moved" is the whole
content of a negative result. `tools/diag_policy_run.py` answers it from a dataset a `--export` run already wrote,
because the task's observation group carries the object's position, the goal's position and the commanded side. The
numbers it reports are pinned here on a fixture whose geometry is known by hand, so the tool's arithmetic - a block
looked up in the layout, a distance, a closest step - cannot be wrong in a way that reads as a result.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from export import (
    ActionRepresentation,
    ActionSpace,
    ArmSpec,
    Episode,
    ExportError,
    ObservationBlock,
    RobotSpec,
    build_dataset,
    write_dataset,
)
from tools.diag_policy_run import main, report

_STEPS = 8
_HEIGHT = 0.03125
"""The object's resting height [m], chosen as a power of two so a float32 dataset stores it exactly: the tool reports
float64 of what the file holds, and 0.03 is 0.029999999329447746 by the time it comes back."""
_OBJECT = "privileged.cup_pos_in_base"
_GOAL = "privileged.goal_pos_in_base"
"""The two blocks the fixture writes, which are the cup family's own terms: the tool is handed them by name. They are
the *privileged* group's, because the object's position is what the simulator knows and a diagnostic may read - the
group named ``policy`` is what a controller on the robot has, and it holds no object at all."""


def _robot() -> RobotSpec:
    """Returns a one-armed robot with two joints and a gripper."""
    return RobotSpec(
        name="test_bot",
        arms=(
            ArmSpec(
                name="arm",
                joint_names=("j0", "j1"),
                gripper_joint_names=("finger1", "finger2"),
                gripper_command_names=("gripper",),
                ee_body="hand",
            ),
        ),
    )


def _dataset(
    tmp_path: Path, *, distance: float, lift: float, travel: float = 0.0, object_term: str = _OBJECT
) -> Path:
    """Writes one episode whose object walks from ``distance`` to zero and rises by ``lift`` over its steps.

    Args:
        tmp_path: Directory to write into.
        distance: The object's distance from the goal at step 0 [m]; it decreases linearly to zero.
        lift: How far the object's centre rises above its start [m].
        travel: How far the arm's first joint moves [rad].
        object_term: What the object's observation block is called; the cube-in-plate family names it its own way.

    Returns:
        The path a reader should be given.
    """
    observation = np.zeros((_STEPS, 6), dtype=np.float32)
    observation[:, 5] = _HEIGHT
    for step in range(_STEPS):
        fraction = step / (_STEPS - 1)
        observation[step, 0] = distance * (1.0 - fraction)
        observation[step, 2] = _HEIGHT + lift * fraction
    joints = np.stack([np.linspace(0.0, travel, _STEPS), np.zeros(_STEPS)], axis=1)
    blocks = (
        ObservationBlock(name=object_term, channels=tuple(f"{object_term}.{index}" for index in range(3))),
        ObservationBlock(name=_GOAL, channels=(f"{_GOAL}.0", f"{_GOAL}.1", f"{_GOAL}.2")),
    )
    episode = Episode(
        index=0,
        arm_count=1,
        state_joint=joints.astype(np.float32),
        state_gripper=np.full((_STEPS, 2), 0.02, dtype=np.float32),
        action_joint=joints.astype(np.float32),
        action_gripper=np.linspace(-1.0, 1.0, _STEPS, dtype=np.float32).reshape(-1, 1),
        fps=30.0,
        observation=observation,
        observation_blocks=blocks,
        success=True,
        extra={"total_return": 12.5},
    )
    dataset = build_dataset([episode], _robot(), ActionSpace.JOINT, ActionRepresentation.ABSOLUTE)
    return write_dataset(dataset, tmp_path / "dataset", "hdf5").parent


def test_it_reads_the_objects_distance_from_the_observation_blocks(tmp_path: Path) -> None:
    """The distance is a difference of two blocks the *task* names, found through the layout rather than by index."""
    dataset = __import__("export").read_dataset(_dataset(tmp_path, distance=0.30, lift=0.0))
    payload = report(dataset)
    episode = payload["episodes"][0]

    assert episode["final_distance_m"] == 0.0, "the fixture arrives exactly"
    assert episode["closest_distance_m"] == 0.0
    assert episode["closest_step"] == _STEPS - 1, "the closest approach is the last frame"
    assert payload["summary"]["successes"] == 1


def test_a_run_that_never_moves_the_object_is_reported_as_such(tmp_path: Path) -> None:
    """The three numbers that tell a negative result apart: closest step zero, no lift, no travel."""
    dataset = __import__("export").read_dataset(_dataset(tmp_path, distance=0.20, lift=0.0))
    summary = report(dataset)["summary"]

    assert summary["highest_cup_m"] == _HEIGHT, "the object never leaves the table"
    assert summary["arm_travel_rad"] == 0.0
    assert summary["command_span"] == 2.0, "the fixture sweeps its command channel's whole range"
    assert summary["command_is_a_command"], "the last action block of a joint-space dataset is the command channel"


def test_the_object_term_is_selectable_because_the_families_name_it_differently(tmp_path: Path) -> None:
    """`--object`: a cube-in-plate run records `privileged.cube_pos_in_base`, and the default is the cup's term.

    The goal block is shared, so one flag states the object - and a dataset the default does not describe is refused by
    name rather than measured against the wrong block.
    """
    cube = "privileged.cube_pos_in_base"
    dataset = __import__("export").read_dataset(
        _dataset(tmp_path, distance=0.25, lift=0.0, object_term=cube)
    )

    with pytest.raises(ExportError, match=cube):
        report(dataset)
    payload = report(dataset, cube)
    assert payload["episodes"][0]["final_distance_m"] == 0.0
    assert payload["summary"]["successes"] == 1
    assert main([str(_dataset(tmp_path / "again", distance=0.25, lift=0.0, object_term=cube)), "--object", cube]) == 0


def test_it_refuses_a_dataset_that_carries_no_observation(tmp_path: Path, capsys) -> None:
    """A recording without the observation group has nothing to measure, and the refusal names what it has."""
    episode = Episode(
        index=0,
        arm_count=1,
        state_joint=np.zeros((4, 2), dtype=np.float32),
        state_gripper=np.zeros((4, 2), dtype=np.float32),
        action_joint=np.zeros((4, 2), dtype=np.float32),
        action_gripper=np.zeros((4, 1), dtype=np.float32),
        fps=30.0,
    )
    dataset = build_dataset([episode], _robot(), ActionSpace.JOINT, ActionRepresentation.ABSOLUTE)
    written = write_dataset(dataset, tmp_path / "plain", "hdf5")

    assert main([str(written)]) == 3
    captured = capsys.readouterr()
    assert "arm.joints" in captured.err + captured.out, "the refusal names the blocks the dataset does have"
