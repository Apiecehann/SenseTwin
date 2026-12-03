"""Per-step multimodal capture for Bench collection."""

from __future__ import annotations

from typing import Any

import numpy as np

from sensetwin.envs.pointcloud_capture import capture_pointclouds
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
    capture.states.append(state)
    capture.actions.append(action)
    capture.add_cameras(sensed, 0)
    _capture_cloud(env, capture, sensed, step, pc_points)
    if record_tactile:
        _capture_tactile(env, capture, peak_pair, peak_pad, step)
    capture.jaw_force.append(
        np.array(
            [
                max(peak_pad.values(), default=0.0),
                peak_pair,
                speed * 10.0,
                activity * 10.0,
                float(env.context(0).fill_fraction),
                0.0,
            ],
            dtype=np.float32,
        )
    )


def _capture_cloud(
    env: Any,
    capture: EpisodeCapture,
    sensed: dict[str, dict[str, Any]],
    step: int,
    pc_points: int,
) -> None:
    if step % 2 and capture.pointcloud:
        capture.pointcloud.append(capture.pointcloud[-1])
        return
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
    if env.visual_tactile is not None and step % 2 == 0:
        snapshot = env.tactile_read(
            0,
            force_n=max(peak_pad.values(), default=peak_pair),
            pad_forces=peak_pad or None,
        )
        capture.add_tactile(
            snapshot,
            include_quad=env.task.robot_mode == "aloha_bimanual",
        )
        return
    if capture.tactile_left:
        _repeat_tactile(capture)


def _repeat_tactile(capture: EpisodeCapture) -> None:
    capture.tactile_left.append(capture.tactile_left[-1])
    capture.tactile_right.append(capture.tactile_right[-1])
    capture.depth_left.append(capture.depth_left[-1])
    capture.depth_right.append(capture.depth_right[-1])
    for frames in capture.quad_rgb.values():
        frames.append(frames[-1])
    for frames in capture.quad_depth.values():
        frames.append(frames[-1])
