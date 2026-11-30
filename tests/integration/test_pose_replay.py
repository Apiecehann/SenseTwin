"""Drawing a recorded pose sequence instead of simulating it: what carries a written pose to the tracer, and what it costs.

A recording can hold where every body of a scene was (`docs/11-recording` §9), and the point of holding it is that the
scene can be drawn again under another light, another paint or another camera **without integrating anything**. That
rests on one mechanism, and this file is where it is measured rather than assumed:

* a pose written into the simulation does **not** reach the tracer on its own — a write marks the environments that need
  their kinematics recomputed, and that mask is consumed by a step (`newton_manager.NewtonManager.invalidate_fk`), so a
  drawing taken straight after a write is a drawing of the state the scene was already in;
* it reaches the tracer through the **kinematics forward** (`NewtonManager.forward`, i.e. ``eval_fk`` over every
  articulation), which integrates nothing;
* so a replayed control step costs one camera read, and the physics the replay replaces is the whole of a real step.

Measured at two environments through the scene camera on this box: a physical control step **86.8 ms**, a replay tick
that writes the arm's joints, writes a body's pose, forwards and draws **2.18 ms**, and the kinematics alone **0.036 ms**
— the replay is the camera read and nothing else. The frames are compared by the share of pixels that changed by more
than 8 of 255, and the floor that makes a "nothing changed" claim meaningful is measured first: two drawings of one
frozen state are **byte-identical**.
"""

from __future__ import annotations

import time

import numpy as np
import pytest

torch = pytest.importorskip("torch")
wp = pytest.importorskip("warp")
pytest.importorskip("isaaclab")

from assets.cache import CacheStatus, verify_asset  # noqa: E402
from assets.manifest import get_spec  # noqa: E402
from hardware.sensors.camera import CAMERA_KIND, frame_rgb  # noqa: E402
from isaaclab_newton.physics.newton_manager import NewtonManager  # noqa: E402
from runtime.cfg import InstanceCfg  # noqa: E402
from tasks.cfg import SensorsCfg  # noqa: E402
from tasks.config_file import load_task_config  # noqa: E402
from tasks.kit import VASE_BODY, vase_object_cfg  # noqa: E402
from tasks.move_cup.cfg import MoveCupPlayCfg  # noqa: E402
from tasks.move_cup.env import MoveCupEnv  # noqa: E402

pytestmark = pytest.mark.slow

NUM_ENVS = 2
"""Two environments, so a pose written into one world is shown not to move the other's frame."""

VIEW = "scene"
"""The fixed camera: the object stands in its frame and the arm sweeps across it."""

SHEET = "examples/configs/move-cup.yml"
"""The shipped task sheet, which is the one place a camera is defined (`docs/02-tasks` §13)."""


def _sensors(views: tuple[str, ...] = (VIEW,)) -> SensorsCfg:
    """Returns the sensor block this file builds: the sheet's entries, narrowed to the views it names.

    The mount is **data** in the sheet — the same numbers `docs/04-hardware` §13.1 records — so this file states no
    camera of its own. Every non-camera entry is kept: the contact sensors are the MDP's own gripper signal, and a run
    that dropped them would not step at all.
    """
    sheet = load_task_config(SHEET).sensors
    others = tuple(entry for entry in sheet.entries if entry.kind != CAMERA_KIND.name)
    return SensorsCfg(entries=(*others, *(sheet.entry(view) for view in views)))

SETTLE_STEPS = 60
"""Steps before anything is measured [steps]: the arm arrives over the first tens of steps and the object settles."""

ARM_OFFSET = 0.4
"""How far the joints are moved [rad] to ask whether a written joint reaches the tracer at all. Large on purpose."""

OUT_OF_VIEW_Z = -5.0
"""Where the object is written to [m]: under the floor, so its pixels are the ones that differ."""

STEP_BUDGET = 30
"""Physical control steps timed [-]. A step is tens of milliseconds, so a handful of them is already a measurement."""

REPLAY_BUDGET = 50
"""Replay ticks timed [-]. A tick is milliseconds and one scene build is expensive, so this one is measured harder."""

MIN_RATIO = 4.0
"""The least a replay tick must be cheaper than a physical step [-]. Measured: **39.7x**."""


def _require_cuda_and_assets() -> None:
    """Skips the file unless a CUDA device and every asset set the scene needs are available."""
    if not wp.get_cuda_devices():
        pytest.skip("needs a CUDA device")
    for name in ("franka_panda", "cups", "vase"):
        spec = get_spec(name)
        status, _ = verify_asset(spec)
        if status is not CacheStatus.COMPLETE:
            pytest.skip(f"asset set {spec.name} is {status.value}; run: python -m assets fetch {spec.name}")


@pytest.fixture(scope="module")
def scene():
    """Builds the play scene with the painted object on the table and hands over what a replay needs.

    Closed on teardown, which is load-bearing rather than tidy: one live simulation per process means a module that
    leaves its environment open makes the next scene build fail on a prim that already exists.

    Yields:
        The environment, the scene camera's sensor and the object's entity.
    """
    _require_cuda_and_assets()
    cfg = MoveCupPlayCfg(sensors=_sensors())
    cfg.scene.vase = vase_object_cfg()
    InstanceCfg(num_envs=NUM_ENVS).apply(cfg)
    env = MoveCupEnv(cfg)
    _step(env, SETTLE_STEPS)
    yield env, env.scene[f"camera_{VIEW}"], env.scene[VASE_BODY.lower()]
    env.close()


def _step(env, count: int = 1) -> None:
    """Steps the environment, so the next frame read is a frame of the physics just stepped."""
    action = torch.zeros((env.num_envs, env.action_manager.total_action_dim), device=env.device)
    action[:, -1] = 1.0
    for _ in range(count):
        env.step(action)


def _redraw(sensor) -> np.ndarray:
    """Returns the state the scene is already in, drawn again, as ``(n, h, w, 3)`` integers.

    A camera renders only when it is **due**, and it is due once per environment step, so two reads with no step
    between them are one buffer under two names. Advancing the camera's own clock by one period makes it due at the
    state it is already in — which is the whole instrument a replay needs, because it is what draws without stepping.
    """
    sensor.update(float(sensor.cfg.update_period))
    frame = frame_rgb(sensor)
    array = frame.detach().cpu().numpy() if hasattr(frame, "detach") else np.asarray(frame)
    return array.astype(np.int16)


def _changed(first: np.ndarray, second: np.ndarray, world: int) -> float:
    """Returns the share of one world's pixels that changed by more than 8 of 255 [-]."""
    return float((np.abs(first[world].astype(int) - second[world].astype(int)).max(axis=-1) > 8).mean())


def _timed(call, count: int) -> float:
    """Returns the mean wall time of ``count`` calls [ms], with the device drained on both sides."""
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(count):
        call()
    torch.cuda.synchronize()
    return (time.perf_counter() - start) / count * 1e3


def test_two_drawings_of_one_frozen_state_are_byte_identical(scene):
    """The floor every "nothing changed" claim below is read against: a drawing costs no physics of its own."""
    _env, sensor, _vase = scene
    assert np.array_equal(_redraw(sensor), _redraw(sensor))


def test_a_written_pose_reaches_the_tracer_only_through_the_kinematics(scene):
    """The mechanism a replay is: a write draws nothing, and a write plus ``eval_fk`` draws the pose.

    Both halves are the claim. Without the first, a replay would be indistinguishable from a step and there would be
    nothing to save; without the second, the recorded poses would be unrenderable and the channel pointless.

    One world's object is moved, so the frame that must change and the frame that must not are two different worlds:
    a write is per environment, and a renderer that drew it for every world would pass a one-world test by accident.
    """
    env, sensor, vase = scene
    before = _redraw(sensor)
    pose = vase.data.body_link_pose_w.torch.reshape(env.num_envs, -1, 7).clone()
    moved = pose.clone()
    moved[0, 0, 2] = OUT_OF_VIEW_Z
    first_world = torch.tensor([0], dtype=torch.int64, device=env.device)

    vase.write_root_pose_to_sim_index(root_pose=moved[:1, 0], env_ids=first_world)
    written = _redraw(sensor)
    assert _changed(before, written, 0) == 0.0, (
        "a pose written into the simulation was drawn without the kinematics being forwarded; a replay's "
        "premise is that a write is inert until something consumes the mask it sets"
    )

    NewtonManager.forward()
    forwarded = _redraw(sensor)
    # The object is 0.33 % of this frame (432 of 129,600 px), so a frame-wide share that moved at all is the object.
    assert _changed(before, forwarded, 0) > 0.0
    assert _changed(before, forwarded, 1) == 0.0, "one world's object moved and another world's frame changed"

    vase.write_root_pose_to_sim_index(root_pose=pose[:1, 0], env_ids=first_world)
    NewtonManager.forward()
    assert _changed(before, _redraw(sensor), 0) == 0.0, "a pose written back and forwarded is the frame it started as"


def test_a_written_joint_reaches_the_tracer_the_same_way(scene):
    """The arm is placed by its joints, so a replay writes those and lets the kinematics place the links."""
    env, sensor, _vase = scene
    before = _redraw(sensor)
    robot = env.scene["robot"]
    arm = env.arm_joint_ids_torch
    ids = torch.arange(env.num_envs, dtype=torch.int64, device=env.device)
    held = robot.data.joint_pos.torch.clone()

    bent = held.clone()
    bent[:, arm] = held[:, arm] + ARM_OFFSET
    robot.write_joint_position_to_sim_index(position=bent[:, arm], joint_ids=arm, env_ids=ids)
    NewtonManager.forward()
    moved = _redraw(sensor)
    assert _changed(before, moved, 0) > 0.0, "a written joint did not move the arm in the frame"

    robot.write_joint_position_to_sim_index(position=held[:, arm], joint_ids=arm, env_ids=ids)
    NewtonManager.forward()
    assert _changed(before, _redraw(sensor), 0) == 0.0


def test_a_replayed_step_costs_a_camera_read_and_not_a_physics_step(scene):
    """What the saving is: the physics a replay replaces is nearly the whole of a control step.

    Measured on this box: **86.8 ms** for a physical step against **2.18 ms** for a replay tick — the read itself is
    **2.40 ms**, so the writes and the kinematics together are inside the noise of the camera.
    """
    env, sensor, vase = scene
    robot = env.scene["robot"]
    arm = env.arm_joint_ids_torch
    ids = torch.arange(env.num_envs, dtype=torch.int64, device=env.device)
    pose = vase.data.body_link_pose_w.torch.reshape(env.num_envs, -1, 7).clone()
    held = robot.data.joint_pos.torch.clone()

    physical = _timed(lambda: _step(env), STEP_BUDGET)

    tick = {"index": 0}

    def replay() -> None:
        index = tick["index"]
        tick["index"] += 1
        shifted = pose.clone()
        shifted[:, 0, 2] = pose[:, 0, 2] + 0.001 * (index % 7)
        vase.write_root_pose_to_sim_index(root_pose=shifted[:, 0], env_ids=ids)
        bent = held.clone()
        bent[:, arm] = held[:, arm] + 0.01 * (index % 5)
        robot.write_joint_position_to_sim_index(position=bent[:, arm], joint_ids=arm, env_ids=ids)
        NewtonManager.forward()
        _redraw(sensor)

    replay_ms = _timed(replay, REPLAY_BUDGET)
    assert replay_ms * MIN_RATIO < physical, (
        f"a replay tick took {replay_ms:.2f} ms against a physical step's {physical:.1f} ms, which is under the "
        f"{MIN_RATIO}x this file requires; a replay that costs a step saves nothing"
    )
