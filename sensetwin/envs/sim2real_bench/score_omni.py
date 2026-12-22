"""Observe Omni mechanisms once after each active control step."""

import numpy as np
import torch

from sensetwin.robots.robotiq import width_for_angle

from .benchmark_scoring import Tracker
from .task_pose import _task_positions


class Mechanism(Tracker):
    def __init__(self, update):
        self.after = update


def make_tracker(ctx):
    build = getattr(ctx.task, "omni_mechanism", None)
    if build is None:
        return Tracker()
    return Mechanism(build(ctx))


def tool(c, arm):
    point = arm.tool_pos()[c.env_id]
    return _task_positions(c, point).detach().cpu().numpy()


def aperture(c, arm):
    row = arm.robot.data.joint_pos.torch[c.env_id]
    if hasattr(arm, "driver_ids"):
        return width_for_angle(float(row[arm.driver_ids[0]]))
    return float(row[arm.finger_ids[0]])


def place(c, name, p, q):
    ids = torch.tensor([c.env_id], device=c.device)
    pose = torch.as_tensor(
        np.r_[p, q], dtype=torch.float32, device=c.device,
    ).reshape(1, 7)
    if not getattr(c, "scripted", False):
        pose[:, :3] += c.scene.env_origins[ids]
    entity = c.scene[name]
    entity.write_root_pose_to_sim_index(root_pose=pose, env_ids=ids)
    entity.write_root_velocity_to_sim_index(
        root_velocity=torch.zeros((1, 6), device=c.device), env_ids=ids,
    )


def local(spec, p):
    deck, _, n, x, y = spec[:5]
    return np.array([x, y, n]) @ (p - deck)


def near(p, target, radius):
    return np.linalg.norm(p - target) < radius
