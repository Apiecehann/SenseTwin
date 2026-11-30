"""Task settings reach the actual success term, including a captured hold latch.

Synthetic device state keeps this a test of config -> wrapper -> Warp execution rather than a grasp experiment.
A speed between the requested threshold and the old hardcoded threshold must interrupt the hold in both families.
"""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("warp")
import warp as wp

from tasks.cfg import EpisodeCfg
from tasks.interfaces import TaskState

DEVICE = "cuda:0" if wp.get_cuda_devices() else "cpu"


def _configured(family: str):
    if family == "move_cup":
        from tasks.move_cup.cfg import MoveCupCfg
        from tasks.move_cup.task import MoveCupTask

        cfg = MoveCupCfg(episode=EpisodeCfg(success_hold_s=0.1), success_max_object_speed=0.02)
        task = MoveCupTask(cfg)
        target, reference = (0.5, 0.1, 0.03), (0.5, 0.0, 0.03)
    else:
        from tasks.cube_plate.cfg import CubePlateCfg
        from tasks.cube_plate.task import CubePlateTask

        cfg = CubePlateCfg(episode=EpisodeCfg(success_hold_s=0.1), success_max_object_speed=0.02)
        task = CubePlateTask(cfg)
        # The cube half-height is 30 mm, the plate's half-thickness is 4 mm, and its origin is 4 mm high.
        target, reference = (0.5, 0.0, 0.038), (0.5, 0.0, 0.004)
    state = TaskState(
        target_pos=target,
        target_quat=(0.0, 0.0, 0.0, 1.0),
        reference_pos=reference,
        gripper_open_ratio=1.0,
        side_sign=1.0,
    )
    return cfg, task, state


def _synthetic_env(state: TaskState):
    poses = [
        wp.array(np.array([[[*position, 0.0, 0.0, 0.0, 1.0]]], dtype=np.float32),
                 dtype=wp.transformf, device=DEVICE)
        for position in (state.target_pos, state.reference_pos, state.reference_pos)
    ]
    velocities = [
        wp.zeros((1, 1), dtype=wp.spatial_vectorf, device=DEVICE)
        for _ in range(3)
    ]
    joints = wp.array(np.array([[0.04, 0.04]], dtype=np.float32), dtype=wp.float32, device=DEVICE)
    robot = SimpleNamespace(data=SimpleNamespace(joint_pos=SimpleNamespace(warp=joints)))
    env = SimpleNamespace(
        num_envs=1,
        device=DEVICE,
        scene={"robot": robot},
        object_pose_warps=lambda: poses,
        object_vel_warps=lambda: velocities,
        finger_joint_ids_wp=wp.array([0, 1], dtype=wp.int32, device=DEVICE),
        target_slot_wp=wp.array([0], dtype=wp.int32, device=DEVICE),
        reference_slot_wp=wp.array([1], dtype=wp.int32, device=DEVICE),
        side_sign_wp=wp.array([1.0], dtype=wp.float32, device=DEVICE),
        success_hold_wp=wp.zeros(1, dtype=wp.int32, device=DEVICE),
        first_success_step_wp=wp.full(1, -1, dtype=wp.int32, device=DEVICE),
        step_count_wp=wp.zeros(1, dtype=wp.int32, device=DEVICE),
    )
    return env, velocities[0]


@pytest.mark.parametrize("family", ["move_cup", "cube_plate"])
@pytest.mark.parametrize("capture", [False, True], ids=["eager", "cuda-graph"])
def test_configured_speed_interrupts_the_configured_hold_and_latched_success_persists(family, capture):
    if capture and DEVICE == "cpu":
        pytest.skip("CUDA graph replay needs a CUDA device")
    cfg, task, state = _configured(family)
    env, target_velocity = _synthetic_env(state)
    out = wp.zeros(1, dtype=wp.bool, device=DEVICE)
    term = cfg.terminations.success

    def launch():
        # Use the production wrapper and its built config, not a second list of hardcoded kernel arguments.
        term.func(env, out, **term.params)

    if capture:
        launch()
        with wp.ScopedCapture(device=DEVICE) as captured:
            launch()
        env.success_hold_wp.zero_()
        env.first_success_step_wp.fill_(-1)
        env.step_count_wp.zero_()
        out.zero_()
        step = lambda: wp.capture_launch(captured.graph)
    else:
        step = launch

    assert task.spec.success.hold_s == pytest.approx(0.1)
    assert task.spec.success.max_object_speed == pytest.approx(0.02)
    # 0.1 s at 30 Hz is three consecutive samples. The fast sample resets a partial hold; after success it stays latched.
    sequence = [
        (0.03, 0, False, -1),
        (0.00, 1, False, -1),
        (0.00, 2, False, -1),
        (0.03, 0, False, -1),
        (0.00, 1, False, -1),
        (0.00, 2, False, -1),
        (0.00, 3, True, 7),
        (0.03, 3, True, 7),
    ]
    for step_number, (speed, hold_count, done, first_success) in enumerate(sequence, 1):
        velocity = np.zeros((1, 1, 6), dtype=np.float32)
        velocity[0, 0, 1] = speed
        target_velocity.assign(velocity)
        expected_predicate = task.success_check(replace(state, target_lin_vel=(0.0, speed, 0.0))).success
        assert expected_predicate is (speed == 0.0)
        step()
        wp.synchronize()
        assert int(env.success_hold_wp.numpy()[0]) == hold_count, f"hold counter at step {step_number}"
        assert bool(out.numpy()[0]) is done, f"success at step {step_number}"
        assert int(env.first_success_step_wp.numpy()[0]) == first_success
        assert int(env.step_count_wp.numpy()[0]) == step_number
