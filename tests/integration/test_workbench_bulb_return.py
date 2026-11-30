"""Bulb return clears the body before recentering (docs/06-control §7)."""

import math

import pytest
import torch


@pytest.mark.slow
@pytest.mark.parametrize("repeat", range(3))
def test_robotiq_regrips_the_supported_bulb_without_knocking_it_over(repeat):
    from control.bulb import BulbScriptedController
    from control.cartesian import PoseServo, grasp_surface_width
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
        # Measured open-hand hover after the first turn. Writes initialize
        # this fixture only; the production controller drives all later motion.
        joints = torch.tensor(
            [
                [
                    0.26486602425575256,
                    -0.2691315710544586,
                    0.18219859898090363,
                    2.1498422622680664,
                    -0.06766335666179657,
                    0.8329402208328247,
                    0.5396197438240051,
                    0.03348756581544876,
                    0.00015159261238295585,
                    0.03375599533319473,
                    -0.032794542610645294,
                    0.033487606793642044,
                    0.00015200064808595926,
                    0.03375408425927162,
                    -0.032791826874017715,
                ]
            ],
            device=env.device,
        )
        previous = torch.tensor(
            [
                [
                    0.26610925793647766,
                    -0.2689436078071594,
                    0.18092910945415497,
                    2.149937629699707,
                    -0.066970594227314,
                    0.8329644203186035,
                    0.5494394302368164,
                    0.03348756581544876,
                    0.00015159870963543653,
                    0.0337560698390007,
                    -0.032794348895549774,
                    0.033487673848867416,
                    0.00015200201596599072,
                    0.03375422582030296,
                    -0.03279208019375801,
                ]
            ],
            device=env.device,
        )
        initial = torch.tensor(
            [
                [
                    0.49919646978378296,
                    0.13044218719005585,
                    0.032211415469646454,
                    -0.015447656624019146,
                    0.052469320595264435,
                    -0.7210934162139893,
                    0.6906755566596985,
                ]
            ],
            device=env.device,
        )
        robot, bulb = env.scene["robot"], env.scene["bulb"]
        robot.write_joint_state_to_sim_index(
            position=joints, velocity=(joints - previous) * 30.0
        )
        bulb.write_root_link_pose_to_sim_index(root_pose=initial)
        velocity = torch.zeros((1, 6), device=env.device)
        velocity[:, :3] = torch.tensor(
            [[2.7956862140854355e-06, 6.123163984739222e-06, -8.732910828257445e-06]],
            device=env.device,
        )
        bulb.write_root_link_velocity_to_sim_index(root_velocity=velocity)
        env.sim.forward()
        controller = BulbScriptedController()
        controller.servo = PoseServo(env, max_tool_step=0.002)
        controller.base_rotation = controller.servo.rotation(env).clone()
        controller.unwind_rotation = controller.base_rotation.clone()
        controller.unwind_position = controller.servo.position(env).clone()
        controller.unwind_position[:, 2] -= 0.08
        controller.return_position = torch.tensor(
            [[0.4933892786502838, 0.11363744735717773, 0.15342876315116882]],
            device=env.device,
        )
        controller.surface_width = 0.024122
        controller.step_index = 430
        for _ in range(500):
            env.step(controller.act(env))
            pose = bulb.data.root_link_pose_w.torch
            assert bool(torch.isfinite(pose).all())
            assert float((pose[:, :3] - initial[:, :3]).norm()) < 0.005
            assert float(quat_to_matrix(pose[:, 3:])[0, 2, 2]) > math.cos(
                math.radians(cfg.align_axis_deg)
            )
            if controller.step_index >= 780:
                break
        else:
            pytest.fail("the controller did not finish recentering and closing")
        assert grasp_surface_width(env) < 0.03
        assert float(env.jaw_forces().max()) > 1.0
    finally:
        env.close()
