"""Measured object-space servo targets and calibrated ALOHA pad-centre TCPs."""

from dataclasses import replace
import numpy as np
import torch
from scipy.spatial.transform import Rotation
from .servos import aloha_top_down


def array(t):
    return t.detach().cpu().numpy().astype(float)


def pose(ctx, name):
    row = array(ctx.scene[name].data.root_link_pose_w.torch[0])
    return row[:3], Rotation.from_quat(row[3:7])


def tcp(arm):
    return array(arm.tool_pos()[0])


def hand(arm):
    return Rotation.from_matrix(array(arm.hand_rot()[0]))


def recalibrate(arm):
    poses = array(arm.robot.data.body_link_pose_w.torch[0])
    pads = []
    for side, s in (("left", -1), ("right", 1)):
        row = poses[arm.robot.body_names.index("aloha_" + side + "_finger_link")]
        pads.append(row[:3] + Rotation.from_quat(row[3:]).apply([0.018, s * 0.0775, 0.0246]))
    palm = poses[arm.hand_id]
    local = Rotation.from_quat(palm[3:]).inv().apply(np.mean(pads, axis=0) - palm[:3])
    arm.tool = replace(arm.tool, local_offset=tuple(local))


def down(ctx, side, yaw=0):
    # Flip about the vertical approach axis so the D405 sits outside the work area.
    yaw += np.pi if side == "left" else -np.pi
    return Rotation.from_matrix(array(aloha_top_down(side, yaw=yaw, device=ctx.device)))


def command(ctx, arm, point, rot, gap, speed=0.009):
    def tensor(a):
        return torch.as_tensor(a, dtype=torch.float32, device=ctx.device)

    arm.command(
        tensor(point),
        tensor(rot.as_matrix()),
        gap,
        max_tool_step=speed,
        orientation_weight=0.45,
        closing_weight=0.9,
        symmetric_jaws=False,
    )


def tracking(arm, measured, desired, pos_bias=None):
    """Map the observed SE(3) object error to a gripper target about its measured contact offset."""
    p, r = measured
    goal, orientation = desired
    delta = orientation * r.inv()
    point = goal + delta.apply(tcp(arm) - p)
    if pos_bias is not None:
        point = point + pos_bias
    return point, delta * hand(arm)


def sample_pose(rng, xyz, spread, yaw_deg):
    from .randomization import pose7_from_xyzyaw

    x, y, z = xyz
    return pose7_from_xyzyaw(
        x + rng.uniform(-spread, spread),
        y + rng.uniform(-spread, spread),
        z,
        np.deg2rad(rng.uniform(-yaw_deg, yaw_deg)),
    )


def light_workcell(stage):
    from pxr import UsdLux

    dome = UsdLux.DomeLight.Get(stage, "/World/Light")
    dome.GetIntensityAttr().Set(920.0)
    base = "/World/envs/env_0/Aloha2Workcell/Light_"
    for name, power in (("FrontFill", 880.0), ("RimSpec", 720.0)):
        UsdLux.RectLight.Get(stage, base + name).GetIntensityAttr().Set(power)
