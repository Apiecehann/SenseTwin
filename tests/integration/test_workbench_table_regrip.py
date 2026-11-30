"""A measured table-leg regrip retains its axis (docs/06-control §7)."""

import math

import pytest
import torch


@pytest.mark.slow
def test_table_turn_does_not_accumulate_slip_after_regripping():
    from control.cartesian import PoseServo
    from control.ikea import IkeaTableScriptedController
    from deps.newton_welds import relative_pose
    from hardware.kinematics import quat_to_matrix
    from runtime.cfg import InstanceCfg
    from tasks.ikea.cfg import IkeaTableCfg
    from tasks.ikea.env import IkeaTableEnv

    cfg = IkeaTableCfg(robot="franka_robotiq")
    InstanceCfg(num_envs=1, seed=7, physics_preset="precise").apply(cfg)
    cfg.sensors.entries = tuple(e for e in cfg.sensors.entries if e.kind != "camera")
    # Measured start of a closed-hand turn on the third leg. State writes only
    # initialize this fixture; all subsequent motion uses normal robot actions.
    body_states = {
        "tabletop": [
            0.45015841722488403,
            5.553615210374119e-06,
            0.0498402938246727,
            6.74209604767384e-06,
            -2.613109609228559e-05,
            -0.000152053456986323,
            1.0,
            -1.085880057871691e-06,
            -9.967794767362648e-07,
            3.770466264541028e-06,
            -2.1127087165950797e-05,
            -7.763185294606956e-07,
            5.710882646781101e-07,
        ],
        "leg_0": [
            0.20043185353279114,
            0.2500711977481842,
            0.06172424927353859,
            -0.001300271600484848,
            0.0009065807098522782,
            0.0019112927839159966,
            0.9999969601631165,
            8.04690171207767e-06,
            1.631128543522209e-05,
            -1.690376302576624e-05,
            -0.0017967993626371026,
            0.0010926268296316266,
            4.28648418164812e-05,
        ],
        "leg_1": [
            0.7004300951957703,
            0.2499331384897232,
            0.06174781545996666,
            0.0005543569568544626,
            0.0005481597618199885,
            0.0052838921546936035,
            0.9999858140945435,
            1.3176966604078189e-05,
            -2.458518065395765e-05,
            -2.3220609364216216e-05,
            0.0023797336034476757,
            0.0016308854101225734,
            -0.00033393382909707725,
        ],
        "leg_2": [
            0.20046432316303253,
            -0.24927763640880585,
            0.07233788073062897,
            0.010364634916186333,
            0.033398598432540894,
            -0.8625224828720093,
            -0.5048090815544128,
            -3.9042337448336184e-05,
            -2.9990682378411293e-05,
            1.2705426343018189e-05,
            0.0024532475508749485,
            -0.00253500253893435,
            1.3083808880764991e-05,
        ],
        "leg_3": [
            0.5201999545097351,
            -0.08984094113111496,
            0.05984249338507652,
            6.8021458901057485e-06,
            -2.6138446628465317e-05,
            -0.00015203790098894387,
            1.0,
            -1.2247479617144563e-06,
            2.6817605203177663e-07,
            1.254431208508322e-05,
            -1.747160240483936e-05,
            -4.2638639570213854e-06,
            5.709550805477193e-07,
        ],
    }
    joint_positions = [
        -0.12726159393787384,
        -0.9900686740875244,
        -0.648479700088501,
        -2.554800033569336,
        -0.46593427658081055,
        1.6832767724990845,
        -2.0251965522766113,
        0.4536724090576172,
        0.00019213324412703514,
        0.4492853879928589,
        -0.44787269830703735,
        0.45367196202278137,
        0.0001750793744577095,
        0.4491606056690216,
        -0.4480932056903839,
    ]
    joint_velocities = [
        -0.002003610134124756,
        -0.0017881393432617188,
        -0.002721548080444336,
        0.0,
        0.0008037686347961426,
        0.00046133995056152344,
        -0.003712177276611328,
        0.00029861927032470703,
        -4.7584762796759605e-08,
        0.0002601742744445801,
        -0.0003898143768310547,
        0.0003075599670410156,
        9.785173460841179e-05,
        0.0004336237907409668,
        -0.0009620189666748047,
    ]
    turns = [37.693851470947266, 37.703224182128906, 4.200214385986328, 0.0]
    env = IkeaTableEnv(cfg)
    try:
        env.reset()
        robot = env.scene["robot"]
        robot.write_joint_state_to_sim_index(
            position=torch.tensor([joint_positions], device=env.device),
            velocity=torch.tensor([joint_velocities], device=env.device),
        )
        for name, state in body_states.items():
            values = torch.tensor([state], device=env.device)
            env.scene[name].write_root_link_pose_to_sim_index(root_pose=values[:, :7])
            env.scene[name].write_root_link_velocity_to_sim_index(
                root_velocity=values[:, 7:]
            )
        env.sim.forward()
        top = env.scene["tabletop"].data.root_link_pose_w.torch
        for index in range(4):
            leg = env.scene[f"leg_{index}"].data.root_link_pose_w.torch
            if index < 2:
                env.welds.set_enabled(
                    f"leg_{index}", True, relative_poses=relative_pose(top, leg)
                )
                env.attached[:, index] = True
            rotation = quat_to_matrix(top[:, 3:]).transpose(1, 2) @ quat_to_matrix(
                leg[:, 3:]
            )
            env.last_yaw[:, index] = torch.atan2(rotation[:, 1, 0], rotation[:, 0, 0])
        env.turns[:] = torch.tensor(turns, device=env.device)
        controller = IkeaTableScriptedController()
        controller.index = 2
        controller.servo = PoseServo(env, max_tool_step=0.002)
        leg = env.scene["leg_2"].data.root_link_pose_w.torch
        controller.rotation = controller.servo.rotation(env).clone()
        controller.offset = controller.servo.position(env) - leg[:, :3]
        controller.grasp_height = (
            controller.offset * quat_to_matrix(leg[:, 3:])[:, :, 2]
        ).sum(-1)
        initial_turn = float(env.turns[0, 2])
        for step in range(160):
            env.step(controller.act(env))
            leg = env.scene["leg_2"].data.root_link_pose_w.torch
            top = env.scene["tabletop"].data.root_link_pose_w.torch
            axis = quat_to_matrix(leg[:, 3:])[:, :, 2]
            delta = controller.servo.position(env) - leg[:, :3]
            sideways = delta - axis * (delta * axis).sum(-1, keepdim=True)
            assert float(sideways.norm()) < 0.005, (step, sideways.tolist())
            relative = quat_to_matrix(top[:, 3:]).transpose(1, 2) @ quat_to_matrix(
                leg[:, 3:]
            )
            assert float(relative[0, 2, 2]) > math.cos(
                math.radians(cfg.align_axis_deg)
            ), step
            assert bool(torch.isfinite(leg).all())
        assert float(env.turns[0, 2]) - initial_turn > 1.0
    finally:
        env.close()
