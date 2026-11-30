"""Knife contact resists axial slip without constraining its pose (docs/02-tasks §14.6)."""

import math

import pytest
import torch


@pytest.mark.slow
def test_robotiq_holds_the_knife_without_accumulating_axial_slip():
    from control.cartesian import PoseServo
    from hardware.kinematics import quat_to_matrix
    from runtime.cfg import InstanceCfg
    from tasks.fruit.cfg import SliceFruitCfg
    from tasks.fruit.env import SliceFruitEnv

    cfg = SliceFruitCfg(robot="flexiv_robotiq")
    InstanceCfg(num_envs=1, seed=7, physics_preset="precise").apply(cfg)
    env = SliceFruitEnv(cfg)
    try:
        # Measured elevated grasp before knife slip. Writes initialize the
        # physical fixture only; every subsequent state comes from simulation.
        joints = torch.tensor(
            [
                [
                    0.07709489017724991,
                    -0.41005438566207886,
                    -0.306619793176651,
                    1.8008326292037964,
                    0.7638452053070068,
                    0.3532985746860504,
                    2.589812755584717,
                    0.7605812549591064,
                    0.0005854542250744998,
                    0.7564088702201843,
                    -0.7471256256103516,
                    0.760581910610199,
                    0.0005804874817840755,
                    0.7564757466316223,
                    -0.746807873249054,
                ]
            ],
            device=env.device,
        )
        velocity = torch.zeros_like(joints)
        velocity[:, :7] = torch.tensor(
            [
                -0.008952881209552288,
                -0.002324902918189764,
                0.005739476066082716,
                -0.0028550417628139257,
                0.004241017624735832,
                -0.003466511843726039,
                -0.0035541194956749678,
            ],
            device=env.device,
        )
        knife_state = torch.tensor(
            [
                [
                    0.5416141748428345,
                    0.022785978391766548,
                    0.17574085295200348,
                    0.6173242330551147,
                    0.35708823800086975,
                    0.595866858959198,
                    0.36924460530281067,
                    -0.0005527798202820122,
                    -7.790095696691424e-05,
                    -1.1764906957978383e-05,
                    0.00044825661461800337,
                    0.007880616001784801,
                    0.008918494917452335,
                ]
            ],
            device=env.device,
        )
        env.scene["robot"].write_joint_state_to_sim(position=joints, velocity=velocity)
        knife = env.scene["knife"]
        knife.write_root_link_pose_to_sim_index(root_pose=knife_state[:, :7])
        knife.write_root_link_velocity_to_sim_index(root_velocity=knife_state[:, 7:])
        env.sim.forward()
        servo = PoseServo(env)
        position, rotation = servo.position(env).clone(), servo.rotation(env).clone()
        relative = rotation.transpose(1, 2) @ quat_to_matrix(
            knife.data.root_link_pose_w.torch[:, 3:]
        )
        for _ in range(180):
            env.step(servo.act(env, position, rotation, cfg.gripper_closed_q))
            pose = knife.data.root_link_pose_w.torch
            assert bool(torch.isfinite(pose).all())
            current = servo.rotation(env).transpose(1, 2) @ quat_to_matrix(pose[:, 3:])
            delta = current @ relative.transpose(1, 2)
            cosine = ((delta.diagonal(dim1=1, dim2=2).sum(-1) - 1) / 2).clamp(-1, 1)
            assert bool((cosine > math.cos(math.radians(1.0))).all())
    finally:
        env.close()
