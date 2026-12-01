"""Unified Episode Randomization Spec & Domain Randomization helpers for Sim2Real Bench."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np


def pose7_from_xyzyaw(x: float, y: float, z: float, yaw_rad: float = 0.0) -> tuple[float, float, float, float, float, float, float]:
    """Return IsaacLab-Newton (x, y, z, qx, qy, qz, qw) pose for a Z-yawed rigid object."""
    return (float(x), float(y), float(z), 0.0, 0.0, math.sin(yaw_rad * 0.5), math.cos(yaw_rad * 0.5))


def pose7_from_pos_quat(
    pos: tuple[float, float, float] | np.ndarray,
    quat_xyzw: tuple[float, float, float, float] | np.ndarray = (0.0, 0.0, 0.0, 1.0),
) -> tuple[float, float, float, float, float, float, float]:
    return (
        float(pos[0]), float(pos[1]), float(pos[2]),
        float(quat_xyzw[0]), float(quat_xyzw[1]), float(quat_xyzw[2]), float(quat_xyzw[3]),
    )


def rot2d_xy(yaw_rad: float, x: float, y: float) -> tuple[float, float]:
    c, s = math.cos(yaw_rad), math.sin(yaw_rad)
    return (c * x - s * y, s * x + c * y)


def transform_local_pt(
    origin_xyz: tuple[float, float, float],
    yaw_rad: float,
    local_xyz: tuple[float, float, float],
) -> tuple[float, float, float]:
    rx, ry = rot2d_xy(yaw_rad, local_xyz[0], local_xyz[1])
    return (origin_xyz[0] + rx, origin_xyz[1] + ry, origin_xyz[2] + local_xyz[2])


def sample_arm_joint_noise(
    rng: np.random.Generator,
    robot_mode: str,
    scale_rad: float = 0.035,
) -> dict[str, list[float]]:
    """Small zero-mean start-pose joint jitter preventing blind open-loop memorization."""
    if scale_rad <= 0.0:
        return {}
    if robot_mode == "franka_robotiq":
        # Slightly smaller jitter on shoulder/elbow, normal on base/wrist
        sig = np.array([1.0, 0.7, 1.0, 0.7, 1.0, 0.8, 1.0], dtype=np.float64) * scale_rad
        return {"robot": rng.uniform(-sig, sig).tolist()}
    elif robot_mode == "aloha_bimanual":
        sig = np.array([1.0, 0.6, 0.6, 0.8, 0.8, 1.0], dtype=np.float64) * scale_rad
        return {
            "robot_left": rng.uniform(-sig, sig).tolist(),
            "robot_right": rng.uniform(-sig, sig).tolist(),
        }
    return {}


@dataclass
class EpisodeSpec:
    """Per-episode randomization contract shared across physics reset, controller, evaluator, and HDF5 metadata."""

    seed: int
    variant_id: int = 0
    # World poses (x, y, z, qx, qy, qz, qw) applied to named scene entities on hot reset
    entity_poses: dict[str, tuple[float, float, float, float, float, float, float]] = field(default_factory=dict)
    # Additive arm joint noise [rad] applied to default_joint_pos on episode reset
    robot_joint_noise: dict[str, list[float]] = field(default_factory=dict)
    # Task-specific sampled latents (e.g. fixture pose, wire variant params, target fill, rattle side, crack side)
    params: dict[str, Any] = field(default_factory=dict)
    # Trajectory execution diversity (prevents overfitting to single constant speed or straight line)
    speed_scale: float = 1.0
    recovery_injected: bool = False
    # Optional Domain Randomization knobs for Sim2Real robustness
    light_scale: float = 1.0
    cam_eye_jitter: tuple[float, float, float] = (0.0, 0.0, 0.0)
    cam_lookat_jitter: tuple[float, float, float] = (0.0, 0.0, 0.0)

    def to_meta_dict(self) -> dict[str, Any]:
        return {
            "seed": int(self.seed),
            "variant_id": int(self.variant_id),
            "entity_poses": {k: [round(float(v), 5) for v in vals] for k, vals in self.entity_poses.items()},
            "params": {
                k: (v.tolist() if isinstance(v, np.ndarray) else v)
                for k, v in self.params.items()
            },
            "speed_scale": round(float(self.speed_scale), 4),
            "recovery_injected": bool(self.recovery_injected),
            "light_scale": round(float(self.light_scale), 4),
        }
