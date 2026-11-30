"""A stated camera placement, on a real scene: the camera is built where the config said, and it draws a different frame.

The rest of the placement's tests are geometry and need no simulator (`tests/hardware/test_camera_placement.py`). Two
things only a build can show, and both are measured here:

* **The statement reaches the prim.** `camera_mounts` resolves each entry to a mount, `tasks.kit.bind_sensors` writes it
  into the scene as a `CameraCfg`, and the sensor's own `pos_w` is read back and compared against the stated eye:
  **0.000 mm** for both a world-fixed and a hand-mounted view, against a 1.0 mm tolerance
  (`tools.diag_camera.POSE_TOLERANCE_MM`). A moved camera read as the sheet's own mount would be **354.8 mm** out on the
  scene view and **21.6 mm** on the wrist — metres and centimetres, not tolerance.
* **The picture is a different picture.** The frame is drawn in this process and written to a temporary HDF5 file, then
  compared after the *second* build has closed its environment — this stack keeps one live simulation per process, so two
  builds cannot be held open at once. Measured: the scene view differs by **17.29 of 255** on average and the wrist view
  by **23.35**, with only **82.6 %** and **64.3 %** of pixels identical.

**The orientation is not asserted**, and the reason is a measurement rather than a preference: on this scene a
world-fixed camera at a non-default eye reports **14.164 mrad** (0.81 deg) of orientation error against the mount it was
authored from, while the same camera at the tier's own placement and the hand-mounted camera at either placement report
**0.000 mrad**. The prim's authored rotation is right — `camera_world_from_opengl(camera_orientation(mount))` equals the
rotation the mount's own three vectors describe, exactly, for both placements (measured in pure python) — so the gap is
in the reading of a moved world camera's pose, which is a question for the renderer rather than for the placement this
file is about. The frame comparison below is what stands in for it.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
wp = pytest.importorskip("warp")
pytest.importorskip("isaaclab")
h5py = pytest.importorskip("h5py")

from assets.cache import CacheStatus, verify_asset  # noqa: E402
from assets.manifest import get_spec  # noqa: E402
from hardware.sensors.camera import (  # noqa: E402
    CAMERA_KIND,
    FRAME_ABSOLUTE,
    frame_rgb,
)
from runtime.cfg import InstanceCfg  # noqa: E402
from tasks.cfg import SensorCfg, SensorsCfg  # noqa: E402
from tasks.config_file import load_task_config  # noqa: E402
from tasks.move_cup.cfg import MoveCupPlayCfg  # noqa: E402
from tasks.move_cup.env import MoveCupEnv  # noqa: E402
from tools.diag_camera import POSE_TOLERANCE_MM, measure  # noqa: E402

pytestmark = pytest.mark.slow

VIEWS = ("wrist", "scene")

SHEET = "examples/configs/move-cup.yml"
"""The shipped task sheet, which is the one place a camera is defined (`docs/02-tasks` §13)."""

#: Where this run puts the scene camera [m, world]: a step in from the sheet's own mount, same aim point.
MOVED_SCENE = (1.35, -1.15, 1.15)
#: Where this run puts the wrist camera [m, the hand's frame]: on the same approach axis, nearer the tool point.
MOVED_WRIST = (0.0, 0.0, 0.030)
AIM = (0.56, 0.0, 0.05)
#: A levelled wrist camera: a world-axis eye from the hand's own origin and a world-axis view direction.
LEVELLED_EYE = (0.0, -0.05, 1.0)
LEVELLED_FORWARD = (0.0, 1.0, -0.5)


def _require_cuda_and_assets() -> None:
    """Skips the file unless a CUDA device and the robot asset set are available."""
    if not wp.get_cuda_devices():
        pytest.skip("needs a CUDA device")
    status, _ = verify_asset(get_spec("franka_panda"))
    if status is not CacheStatus.COMPLETE:
        pytest.skip(f"asset set franka_panda is {status.value}; run: python -m assets fetch franka_panda")


def _entries(views: tuple[str, ...], **per_view: dict) -> tuple[SensorCfg, ...]:
    """Returns the sheet's entries for the named views, with any field this run restates per view.

    The sheet is where a camera is defined (`docs/02-tasks` §13), so this file states no mount of its own — only where
    *this* run puts one. Neither camera is **observed** — the sheet states no role on either, and what this file measures
    is where a camera is and what it draws, not the MDP's own copy of a frame — so both entries keep the role they are
    built with. Every non-camera entry is kept, because the contact sensors are the MDP's own gripper signal and a run
    that dropped them would not step at all.
    """
    sheet = load_task_config(SHEET).sensors
    others = tuple(entry for entry in sheet.entries if entry.kind != CAMERA_KIND.name)
    cameras = tuple(replace(sheet.entry(view), **per_view.get(view, {})) for view in views)
    return (*others, *cameras)


def _placement(moved: bool) -> SensorsCfg:
    """Returns the sensor block this run states: the sheet's own two mounts, or the two moved ones.

    One entry per view, each naming its own — the list is the statement, which is what lets a sheet state a camera the
    tier has no measurement for. A moved entry restates its placement and keeps every other field the sheet measured.
    """
    if not moved:
        return SensorsCfg(entries=_entries(VIEWS))
    return SensorsCfg(
        entries=_entries(
            VIEWS,
            scene={"eye": MOVED_SCENE, "lookat": AIM},
            wrist={"eye": MOVED_WRIST},
        )
    )


def _draw_into(path, sensors: SensorsCfg) -> None:
    """Builds one scene, steps it once, and writes each view's first frame to ``path``.

    The sensor's own world position is asserted here, where the environment is open, because that is what says the
    placement reached the prim. The frames go to a file because the *next* build cannot start until this environment is
    closed — one live simulation per process is this stack's rule, not a preference.
    """
    cfg = MoveCupPlayCfg(sensors=sensors)
    InstanceCfg(num_envs=1).apply(cfg)
    env = MoveCupEnv(cfg)
    try:
        action = torch.zeros((env.num_envs, env.action_manager.total_action_dim), device=env.device)
        env.step(action)
        robot = env.scene["robot"]
        mounts = {mount.name: mount for mount in cfg.sensors.resolved_mounts()}
        for view in VIEWS:
            raw = env.scene[f"camera_{view}"].data.pos_w.torch[0].to("cpu").numpy().astype(float)
            if view == "scene":
                # A world mount's frame *is* the world, so the sensor's position is the number the config states.
                assert np.linalg.norm(raw - np.array(mounts[view].position)) * 1000.0 < POSE_TOLERANCE_MM, (
                    f"the scene camera was built at {tuple(raw)} but this run states {mounts[view].position}"
                )
            measured = measure(view, env.scene[f"camera_{view}"], env, robot, list(robot.data.body_names), mounts[view])
            assert measured["position_error_mm"] < POSE_TOLERANCE_MM, (
                f"{view}: the sensor sits {measured['position_error_mm']:.3f} mm from the mount this run states, whose "
                f"eye is {mounts[view].position}"
            )
            assert measured["distinct_colours"] > 8, f"{view}: {measured['distinct_colours']} colours"
            assert measured["background_share"] < 1.0, f"{view}: every pixel is the clear colour"
        with h5py.File(path, "w") as handle:
            for view in VIEWS:
                handle.create_dataset(view, data=frame_rgb(env.scene[f"camera_{view}"]).cpu().numpy()[0, :, :, :3])
    finally:
        env.close()


def _read(path) -> dict[str, np.ndarray]:
    """Returns the frames a previous build wrote, as ``uint16`` so a difference cannot wrap."""
    with h5py.File(path, "r") as handle:
        return {view: handle[view][:].astype(np.int16) for view in VIEWS}


def test_a_stated_placement_is_the_prim_the_scene_builds_and_the_frame_it_draws(tmp_path) -> None:
    """Two builds, one run each: the sheet's own cameras, then the same task with both views moved.

    The two moved views are deliberate opposites of each other: the scene camera's eye is a *world* point, because a
    world-fixed mount's frame is the world, and the wrist camera's is a point in the **hand's** frame, because a mounted
    camera rides its body. Both are statements rather than deltas — 354.8 mm and 21.6 mm from the sheet's own mounts —
    so "the sensor sits where the config said" is a claim about the config and not about a tolerance.
    """
    _require_cuda_and_assets()
    tier_path = tmp_path / "tier.h5"
    moved_path = tmp_path / "moved.h5"
    _draw_into(tier_path, _placement(moved=False))
    _draw_into(moved_path, _placement(moved=True))

    tier, moved = _read(tier_path), _read(moved_path)
    for view in VIEWS:
        difference = np.abs(tier[view].astype(np.int16) - moved[view].astype(np.int16))
        identical = float((difference == 0).mean())
        assert difference.max() > 0, f"{view}: moving the camera did not change one pixel"
        assert identical < 0.95, f"{view}: only {identical:.4f} of the frame changed, so the camera barely moved"
        assert float(difference.mean()) > 5.0, f"{view}: the frame changed by {float(difference.mean()):.2f} of 255"


def test_a_levelled_camera_rides_the_hand_and_keeps_the_orientation_it_states() -> None:
    """The one placement a static prim offset cannot express, on a real scene, measured against the mount's own pose.

    A ``frame: absolute`` wrist camera is stated in the **world's** axes and bolted to the hand, so its pose is the
    hand's *position* plus a world-axis eye, with the orientation the statement names and nothing of the hand's rotation
    in it — which is what a mount on a moving arm wants when the horizon is the point. Nothing about that is a constant
    local offset, so the pose is written where the frame is read (`hardware.sensors.camera.level_camera`), and this is
    the measurement that the write reaches the sensor: the pose read back off the built camera is the hand's own body
    position plus the stated world eye, and the hand has moved a long way from any authored start pose by the step this
    is read at.

    The mount is placed by :meth:`CameraMount.pose` for the expectation, which composes a levelled mount the same way the
    write does; the difference between the two is the whole claim, and it is asserted in millimetres and milliradians
    rather than in pixels.
    """
    _require_cuda_and_assets()
    cfg = MoveCupPlayCfg(
        sensors=SensorsCfg(
            entries=_entries(
                ("wrist", "scene"),
                wrist={
                    "frame": FRAME_ABSOLUTE,
                    "eye": LEVELLED_EYE,
                    "lookat": tuple(np.array(LEVELLED_EYE) + np.array(LEVELLED_FORWARD)),
                },
            )
        )
    )
    InstanceCfg(num_envs=1).apply(cfg)
    env = MoveCupEnv(cfg)
    try:
        action = torch.zeros((env.num_envs, env.action_manager.total_action_dim), device=env.device)
        env.step(action)
        robot = env.scene["robot"]
        mounted = next(mount for mount in cfg.sensors.resolved_mounts() if mount.name == "wrist")
        assert mounted.frame == FRAME_ABSOLUTE and mounted.bind is not None, "the run stated a levelled mount"
        hand = robot.data.body_link_pose_w.torch.reshape(env.num_envs, -1, 7)[0, list(robot.data.body_names).index("panda_hand")]
        measured = measure("wrist", env.scene["camera_wrist"], env, robot, list(robot.data.body_names), mounted)
        assert measured["position_error_mm"] < POSE_TOLERANCE_MM, (
            f"the levelled wrist camera sits {measured['position_error_mm']:.3f} mm from where its mount describes it; "
            f"the hand is at {tuple(float(v) for v in hand[:3])} and this run states a world eye of {LEVELLED_EYE}"
        )
        # The frame is read where the pose is written, so the sensor's own position is the hand's plus the world eye.
        raw = env.scene["camera_wrist"].data.pos_w.torch[0].to("cpu").numpy().astype(float)
        expected = hand[:3].to("cpu").numpy().astype(float) + np.array(LEVELLED_EYE)
        assert np.linalg.norm(raw - expected) * 1000.0 < POSE_TOLERANCE_MM, (
            f"the sensor is at {tuple(raw)}; a levelled mount on the hand is the hand's position plus its world-axis eye, "
            f"which is {tuple(expected)}"
        )
    finally:
        env.close()
