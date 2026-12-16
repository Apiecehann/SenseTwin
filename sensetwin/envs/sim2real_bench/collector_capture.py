"""Per-step multimodal capture for Bench collection."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from sensetwin.envs.sim2real_bench.collector_hdf5 import EpisodeCapture


def capture_step(
    env: Any,
    capture: EpisodeCapture,
    sensed: dict[str, dict[str, Any]],
    *,
    peak_pair: float,
    peak_pad: dict[str, float],
    speed: float,
    activity: float,
    step: int,
    pc_points: int,
    record_tactile: bool,
) -> None:
    """Appends one synchronized step to the episode buffer."""
    state, action = env.read_state_action(0)
    if env.task.robot_mode == "franka_robotiq":
        extra = np.r_[state[8:], state[7], action[7]].astype(np.float32)
        if capture.contract["state_mode"] == "real8":
            from sensetwin.robots.robotiq import width_for_angle

            state = state[:8].copy()
            action = action.copy()
            widths = width_for_angle(torch.tensor([state[7], action[7]])) * 2.0
            state[7], action[7] = widths.clamp(0.0, 0.085).tolist()
    else:
        arms = state.reshape(2, 20)
        extra = arms[:, 7:].flatten()
        if capture.contract["state_mode"] == "real8":
            state = arms[:, :7].flatten()
    capture.proprio_extra.append(extra)
    capture.states.append(state)
    capture.actions.append(action)
    capture.add_cameras(sensed, 0)
    _capture_cloud(env, capture, sensed, step, pc_points)
    if record_tactile:
        _capture_tactile(env, capture, peak_pair, peak_pad, step)
    capture.jaw_force.append(_read_jaw_force_6d(env, peak_pad))
    capture.contact_aux.append(
        np.array(
            [
                float(max(peak_pad.values(), default=0.0)),
                float(peak_pair),
                float(speed),
                float(activity),
                float(env.context(0).fill_fraction),
            ],
            dtype=np.float32,
        )
    )


def _read_jaw_force_6d(env: Any, peak_pad: dict[str, float]) -> np.ndarray:
    """Reads physical 6D world jaw contact forces `[left_xyz, right_xyz]` [N] for world zero."""
    native = getattr(env, "jaw_forces_6d", None)
    if callable(native):
        arr = np.asarray(native(), dtype=np.float32).reshape(-1, 6)
        return arr[0].copy()
    if hasattr(env, "num_envs") and hasattr(env, "scene"):
        from sensetwin.envs.sensed import jaw_forces_6d

        return jaw_forces_6d(env)[0].copy()
    left_n = sum(float(v) for k, v in peak_pad.items() if str(k).lower().endswith("left"))
    right_n = sum(float(v) for k, v in peak_pad.items() if str(k).lower().endswith("right"))
    return np.array([0.0, 0.0, left_n, 0.0, 0.0, right_n], dtype=np.float32)


def _capture_cloud(
    env: Any,
    capture: EpisodeCapture,
    sensed: dict[str, dict[str, Any]],
    step: int,
    pc_points: int,
) -> None:
    del step
    from sensetwin.envs.pointcloud_capture import capture_pointclouds

    cloud = capture_pointclouds(
        env,
        (0,),
        sensed=sensed,
        num_points=pc_points,
    )[0].points
    if cloud is None:
        cloud = np.zeros((pc_points, 6), dtype=np.float32)
    capture.pointcloud.append(cloud)


def _capture_tactile(
    env: Any,
    capture: EpisodeCapture,
    peak_pair: float,
    peak_pad: dict[str, float],
    step: int,
) -> None:
    if env.visual_tactile is not None:
        snapshot = env.tactile_read(
            0,
            force_n=max(peak_pad.values(), default=peak_pair),
            pad_forces=peak_pad or None,
        )
        capture.add_tactile(
            snapshot,
            include_quad=env.task.robot_mode == "aloha_bimanual",
        )
