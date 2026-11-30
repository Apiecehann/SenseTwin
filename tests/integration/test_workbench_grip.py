"""Physical grasp and release regressions (docs/06-control §7)."""

import math

import pytest
import torch


@pytest.mark.slow
def test_robotiq_lifts_and_turns_the_table_leg_without_a_contact_impulse():
    from control.ikea import IkeaTableScriptedController
    from hardware.kinematics import quat_to_matrix
    from runtime.cfg import InstanceCfg
    from tasks.ikea.cfg import IkeaTableCfg
    from tasks.ikea.env import IkeaTableEnv

    cfg = IkeaTableCfg(robot="franka_robotiq")
    InstanceCfg(num_envs=1, seed=7, physics_preset="precise").apply(cfg)
    env = IkeaTableEnv(cfg)
    try:
        env.reset()
        controller = IkeaTableScriptedController()
        highest = 0.0
        for _ in range(450):
            env.step(controller.act(env))
            leg = env.scene["leg_0"].data
            pose = leg.root_link_pose_w.torch
            assert bool(torch.isfinite(pose).all())
            assert float(leg.root_com_vel_w.torch[:, :3].norm(dim=-1).max()) < 1.0
            highest = max(highest, float(pose[0, 2]))
        assert highest > 0.2
        assert float(env.turns[0, 0]) > 4.0
        assert (
            float((pose[:, :2] - env.leg_target(0)[:, :2]).norm(dim=-1).max()) < 0.002
        )
        assert float(quat_to_matrix(pose[:, 3:])[0, 2, 2]) > math.cos(math.radians(5))
    finally:
        env.close()


@pytest.mark.slow
def test_bulb_regrip_opens_gently_before_retreating():
    from control.bulb import BulbScriptedController
    from control.cartesian import PoseServo
    from hardware.kinematics import quat_to_matrix
    from runtime.cfg import InstanceCfg
    from tasks.bulb.cfg import BulbCfg
    from tasks.bulb.env import BulbEnv

    cfg = BulbCfg(robot="flexiv_panda")
    InstanceCfg(num_envs=1, seed=7, physics_preset="precise").apply(cfg)
    env = BulbEnv(cfg)
    try:
        env.reset()
        # Measured pre-opening state; state writes initialize this fixture only.
        joints = torch.tensor(
            [
                [
                    0.8419722318649292,
                    -0.625670313835144,
                    -0.36447450518608093,
                    2.117844820022583,
                    0.4937911927700043,
                    1.0982948541641235,
                    1.768882393836975,
                    0.02168142795562744,
                    0.022194216027855873,
                ]
            ],
            device=env.device,
        )
        previous = torch.tensor(
            [
                [
                    0.8419603109359741,
                    -0.625658392906189,
                    -0.3644477128982544,
                    2.117844820022583,
                    0.4937673509120941,
                    1.0983023643493652,
                    1.7689062356948853,
                    0.021682133898139,
                    0.022190144285559654,
                ]
            ],
            device=env.device,
        )
        initial = torch.tensor(
            [
                [
                    0.5000029802322388,
                    0.13001102209091187,
                    0.02959519810974598,
                    -0.00005927695019636303,
                    0.00003167731483699754,
                    0.14869552850723267,
                    -0.9888830184936523,
                ]
            ],
            device=env.device,
        )
        velocity = torch.tensor(
            [
                [
                    0.000008864113624440506,
                    0.00001884104494820349,
                    -0.000014328944416774902,
                    0.0,
                    0.0,
                    0.0,
                ]
            ],
            device=env.device,
        )
        robot, bulb = env.scene["robot"], env.scene["bulb"]
        robot.write_joint_state_to_sim_index(
            position=joints,
            velocity=(joints - previous) * 30.0,
        )
        bulb.write_root_link_pose_to_sim_index(root_pose=initial)
        bulb.write_root_link_velocity_to_sim_index(root_velocity=velocity)
        env.sim.forward()
        controller = BulbScriptedController()
        controller.servo = PoseServo(env, max_tool_step=0.002)
        controller.base_rotation = controller.servo.rotation(env).clone()
        controller.offset = controller.servo.position(env) - initial[:, :3]
        controller.step_index = 180
        for _ in range(110):
            env.step(controller.act(env))
            pose = bulb.data.root_link_pose_w.torch
            assert float((pose[:, :3] - initial[:, :3]).norm(dim=-1).max()) < 0.00015
            assert float(quat_to_matrix(pose[:, 3:])[0, 2, 2]) > math.cos(
                math.radians(1)
            )
        assert controller.last_phase in ("clear_bulb", "unwind")
    finally:
        env.close()
