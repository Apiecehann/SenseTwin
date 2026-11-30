"""Finite contact patches transmit a wrist rotation (docs/02-tasks §14.6)."""

import math

import pytest
import torch


@pytest.mark.slow
def test_robotiq_bulb_grasp_carries_rotation_about_the_closing_axis():
    from control.cartesian import PoseServo
    from hardware.kinematics import quat_to_matrix
    from runtime.cfg import InstanceCfg
    from tasks.bulb.cfg import BulbCfg
    from tasks.bulb.env import BulbEnv

    cfg = BulbCfg(robot="flexiv_robotiq")
    InstanceCfg(num_envs=1, seed=7, physics_preset="precise").apply(cfg)
    cfg.sensors.entries = tuple(e for e in cfg.sensors.entries if e.kind != "camera")
    env = BulbEnv(cfg)
    try:
        env.reset()
        # An elevated, measured grasp. No object or joint state is written after
        # fixture initialization; hand reorientation uses the normal action path.
        joints = torch.tensor(
            [
                [
                    -0.07391409575939178,
                    -0.21645186841487885,
                    -0.0291278213262558,
                    2.189289093017578,
                    0.010002333670854568,
                    0.8348551392555237,
                    -0.08403777331113815,
                    0.3708347976207733,
                    5.930670886300504e-05,
                    0.3693682849407196,
                    -0.3581293523311615,
                    0.3708350956439972,
                    6.318914529401809e-05,
                    0.36938992142677307,
                    -0.35811564326286316,
                ]
            ],
            device=env.device,
        )
        pose = torch.tensor(
            [
                [
                    0.4750850200653076,
                    -0.1591997742652893,
                    0.12847909331321716,
                    -0.0005295227165333927,
                    -0.0013268424663692713,
                    -0.0008500055992044508,
                    0.9999985694885254,
                ]
            ],
            device=env.device,
        )
        robot, bulb = env.scene["robot"], env.scene["bulb"]
        robot.write_joint_state_to_sim_index(
            position=joints, velocity=torch.zeros_like(joints)
        )
        bulb.write_root_link_pose_to_sim_index(root_pose=pose)
        bulb.write_root_link_velocity_to_sim_index(
            root_velocity=torch.zeros((1, 6), device=env.device)
        )
        env.sim.forward()
        servo = PoseServo(env, max_tool_step=0.002)
        position, rotation = servo.position(env).clone(), servo.rotation(env).clone()
        relative = rotation.transpose(1, 2) @ quat_to_matrix(pose[:, 3:])
        left, right = servo.tool.body_ids
        bodies = robot.data.body_link_pose_w.torch
        axis = bodies[:, left, :3] - bodies[:, right, :3]
        axis = axis / axis.norm(dim=-1, keepdim=True)
        skew = torch.zeros((1, 3, 3), device=env.device)
        skew[:, 0, 1], skew[:, 0, 2] = -axis[:, 2], axis[:, 1]
        skew[:, 1, 0], skew[:, 1, 2] = axis[:, 2], -axis[:, 0]
        skew[:, 2, 0], skew[:, 2, 1] = -axis[:, 1], axis[:, 0]
        identity = torch.eye(3, device=env.device).unsqueeze(0)
        for step in range(180):
            angle = math.radians(12.0) * min(max(step - 30, 0) / 60, 1.0)
            turn = (
                identity
                + math.sin(angle) * skew
                + (1 - math.cos(angle)) * (skew @ skew)
            )
            env.step(servo.act(env, position, turn @ rotation, cfg.gripper_closed_q))
            current = servo.rotation(env).transpose(1, 2) @ quat_to_matrix(
                bulb.data.root_link_pose_w.torch[:, 3:]
            )
            delta = current @ relative.transpose(1, 2)
            cosine = ((delta.diagonal(dim1=1, dim2=2).sum(-1) - 1) / 2).clamp(-1, 1)
            assert bool((cosine > math.cos(math.radians(2.0))).all()), (
                step,
                torch.rad2deg(torch.acos(cosine)).tolist(),
            )
        actual = servo.rotation(env) @ rotation.transpose(1, 2)
        angle = torch.acos(
            ((actual.diagonal(dim1=1, dim2=2).sum(-1) - 1) / 2).clamp(-1, 1)
        )
        assert float(angle.min()) > math.radians(10.0)
        assert float(bulb.data.root_link_pose_w.torch[:, 2].min()) > 0.08
    finally:
        env.close()
