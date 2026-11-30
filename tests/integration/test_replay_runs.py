"""A replay's write into a live scene: the numbers it puts in are the numbers the recording holds.

``tools/replay_render.py`` is mostly a reader and a copier, and its unit tests cover that half with no scene at all.
What they cannot cover is the *seam*: which joints the tool writes, in what order, and whether a body's recorded pose is
where the body then is. A permuted joint order draws an arm that is plausibly wrong — every frame still looks like a
robot — so this is checked against the simulation's own read-back rather than against a picture.

The recording is written here from the scene's own state and then perturbed by a **distinct** amount per joint, because
a uniform offset would come back the same under any permutation of the columns, which is exactly the mistake this file
exists to catch.
"""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")
wp = pytest.importorskip("warp")
pytest.importorskip("isaaclab")

from assets.cache import CacheStatus, verify_asset  # noqa: E402
from assets.manifest import get_spec  # noqa: E402
from export.episode import ArmSpec, RobotSpec  # noqa: E402
from export.record import BatchStep  # noqa: E402
from hardware.sensors.camera import CAMERA_KIND  # noqa: E402
from recording.reader import read_recording  # noqa: E402
from recording.recorder import RunRecorder  # noqa: E402
from recording.schema import STATE_GRIPPER, STATE_JOINT, scene_path  # noqa: E402
from runtime.cfg import InstanceCfg  # noqa: E402
from runtime.record import body_pose, scene_body_names  # noqa: E402
from tasks.cfg import SensorsCfg  # noqa: E402
from tasks.config_file import load_task_config  # noqa: E402
from tasks.kit import TABLE_BODY  # noqa: E402
from tasks.move_cup.cfg import MoveCupPlayCfg  # noqa: E402
from tasks.move_cup.env import MoveCupEnv  # noqa: E402
from tools.replay_render import _write_poses  # noqa: E402

pytestmark = pytest.mark.slow

NUM_ENVS = 2
"""Two environments, so a write to one world is shown not to be a write to both."""

SETTLE_STEPS = 60
"""Steps before the state is read [steps]: the arm arrives over the first tens of steps."""

JOINT_STEP = 0.1
"""The joint move per column [rad], multiplied by the column's index: distinct, so a permuted write shows up."""

BODY_LIFT = 0.05
"""How far the recorded body is lifted [m], which no forward pass can produce on its own."""

SHEET = "examples/configs/move-cup.yml"
"""The shipped task sheet, which is the one place a camera is defined (`docs/02-tasks` §13)."""


def _sensors(views: tuple[str, ...] = ("scene",)) -> SensorsCfg:
    """Returns the sensor block this file builds: the sheet's entries, narrowed to the views it names.

    The mount is **data** in the sheet — the same numbers `docs/04-hardware` §13.1 records — so this file states no
    camera of its own. Every non-camera entry is kept: the contact sensors are the MDP's own gripper signal, and a run
    that dropped them would not step at all.
    """
    sheet = load_task_config(SHEET).sensors
    others = tuple(entry for entry in sheet.entries if entry.kind != CAMERA_KIND.name)
    return SensorsCfg(entries=(*others, *(sheet.entry(view) for view in views)))


def _require_cuda_and_assets() -> None:
    """Skips the file unless a CUDA device and every asset set the scene needs are available."""
    if not wp.get_cuda_devices():
        pytest.skip("needs a CUDA device")
    for name in ("franka_panda", "cups"):
        status, _ = verify_asset(get_spec(name))
        if status is not CacheStatus.COMPLETE:
            pytest.skip(f"asset set {name} is {status.value}; run: python -m assets fetch {name}")


def _joint_ids(env) -> torch.Tensor:
    """Returns the articulation's joint columns in the order the recording's two state channels are in: arm, gripper."""
    fingers = torch.tensor(list(env.finger_joint_ids), dtype=torch.int64, device=env.device)
    return torch.cat([env.arm_joint_ids_torch, fingers])


def _state(env, bodies) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Returns the simulation's own joints and body poses, in the recording's own column order."""
    robot = env.scene["robot"]
    joints = robot.data.joint_pos.torch[:, _joint_ids(env)].detach().cpu().numpy().astype(np.float64)
    return joints, {body: body_pose(env, body).astype(np.float64) for body in bodies}


def _robot_spec(env) -> RobotSpec:
    """Returns the scene's own articulation as the robot description a recorder is opened with."""
    names = list(env.scene["robot"].root_view.joint_names)
    return RobotSpec(
        name="franka_panda",
        arms=(
            ArmSpec(
                name="arm",
                joint_names=tuple(names[int(index)] for index in env.arm_joint_ids),
                gripper_joint_names=tuple(names[int(index)] for index in env.finger_joint_ids),
                gripper_command_names=("gripper",),
                ee_body="panda_hand",
            ),
        ),
    )


def _record_two_rows(env, path) -> tuple[object, tuple[str, ...], int]:
    """Writes a recording of two states — the scene as it is, and the scene with every joint and one body moved.

    Returns:
        The recording, the bodies it holds, and how many joints and grippers its state channels are wide.
    """
    bodies = scene_body_names(env)
    joints, poses = _state(env, bodies)
    widths = (int(len(env.arm_joint_ids)), int(joints.shape[-1] - len(env.arm_joint_ids)))
    offsets = np.array([JOINT_STEP * (index + 1) for index in range(joints.shape[-1])], dtype=np.float64)
    lifted = {body: pose.copy() for body, pose in poses.items()}
    lifted[TABLE_BODY.lower()][:, 2] += BODY_LIFT

    recorder = RunRecorder(
        path,
        robot=_robot_spec(env),
        fps=30.0,
        num_envs=NUM_ENVS,
        task="seam",
        scene_bodies=bodies,
    )
    for joint_row, pose_row in ((joints, poses), (joints + offsets, lifted)):
        recorder.log_row(
            BatchStep(
                env_ids=np.arange(NUM_ENVS, dtype=np.int64),
                joint_position=joint_row[:, : widths[0]],
                gripper_position=joint_row[:, widths[0] :],
                action_joint=joint_row[:, : widths[0]],
                action_gripper=np.zeros((NUM_ENVS, 1), dtype=np.float64),
                scene_pose={body: pose_row[body] for body in bodies},
            )
        )
    recorder.close()
    # Read and then removed: the file is this module's scratch, and leaving it behind would let a later run of it read
    # the previous run's numbers.
    recording = read_recording(path)
    path.unlink()
    return recording, bodies, widths[0]


@pytest.fixture(scope="module")
def scene(tmp_path_factory):
    """Builds the play scene with a camera and hands over the environment and a recording of two of its states.

    The recording is written from the live scene rather than collected by a run, because what is under test is the
    *write* half of a replay and a collection would cost a second scene build to say the same thing.

    Yields:
        The environment, the recording, its body names and the width of its arm-joint columns.
    """
    _require_cuda_and_assets()
    cfg = MoveCupPlayCfg(sensors=_sensors())
    InstanceCfg(num_envs=NUM_ENVS).apply(cfg)
    env = MoveCupEnv(cfg)
    action = torch.zeros((env.num_envs, env.action_manager.total_action_dim), device=env.device)
    action[:, -1] = 1.0
    for _ in range(SETTLE_STEPS):
        env.step(action)
    try:
        yield env, *_record_two_rows(env, tmp_path_factory.mktemp("replay-seam") / "seam.rrd")
    finally:
        env.close()


def test_the_write_puts_the_recorded_numbers_into_the_scene(scene) -> None:
    """The seam: what the recording holds is what the simulation then reports, joint by joint and body by body."""
    from isaaclab_newton.physics.newton_manager import NewtonManager

    env, recording, bodies, arm_width = scene
    for row in (0, 1):
        _write_poses(env, recording, row, bodies)
        NewtonManager.forward()
        joints, poses = _state(env, bodies)
        want = np.concatenate(
            [recording.channel(STATE_JOINT)[row], recording.channel(STATE_GRIPPER)[row]], axis=-1
        )
        np.testing.assert_allclose(
            joints, want, atol=1e-5, err_msg=f"row {row}: the joints in the scene are not the ones recorded"
        )
        assert arm_width == recording.channel(STATE_JOINT).shape[-1]
        for body in bodies:
            np.testing.assert_allclose(
                poses[body],
                recording.channel(scene_path(body))[row],
                atol=1e-5,
                err_msg=f"row {row}: {body} is not where the recording says it is",
            )


def test_the_recording_s_two_rows_are_two_states(scene) -> None:
    """The control that makes the assertions above mean something: the perturbation is really a perturbation.

    And it is *distinctly* perturbed, column by column: a write that permuted the joints would put the right numbers in
    the wrong places, which a uniform offset could not tell apart from a correct one.
    """
    from isaaclab_newton.physics.newton_manager import NewtonManager

    env, recording, bodies, _arm_width = scene
    _write_poses(env, recording, 0, bodies)
    NewtonManager.forward()
    first, first_poses = _state(env, bodies)
    _write_poses(env, recording, 1, bodies)
    NewtonManager.forward()
    second, second_poses = _state(env, bodies)

    assert not np.allclose(first, second), "the second row wrote the state the first one did"
    moved = second[0] - first[0]
    assert moved.min() > 0.0, "every joint was meant to move"
    assert len(set(np.round(moved, 6).tolist())) == moved.shape[0], "the per-column offsets are not distinct"
    lifted = second_poses[TABLE_BODY.lower()][0, 2] - first_poses[TABLE_BODY.lower()][0, 2]
    assert lifted == pytest.approx(BODY_LIFT, abs=1e-5), f"the body moved {lifted} m where {BODY_LIFT} was recorded"
