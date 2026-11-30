"""Physical clearance before table threading (docs/02-tasks §14.5)."""

import itertools

import pytest
import torch


@pytest.mark.slow
def test_table_entry_clears_stud_before_lateral_alignment():
    from pxr import Usd, UsdGeom

    from control.cartesian import grasp_surface_width
    from control.ikea import IkeaTableScriptedController, _LegPick
    from deps.newton_welds import relative_pose
    from hardware.kinematics import quat_to_matrix
    from runtime.cfg import InstanceCfg
    from tasks.ikea.cfg import IkeaTableCfg
    from tasks.ikea.env import IkeaTableEnv

    cfg = IkeaTableCfg(robot="franka_robotiq")
    InstanceCfg(num_envs=1, seed=7, physics_preset="precise").apply(cfg)
    cfg.sensors.entries = tuple(e for e in cfg.sensors.entries if e.kind != "camera")
    # Measured handover after placing the fourth leg. The first three legs
    # are already connected; the fourth shaft is offset beside its stud.
    # State writes initialize this fixture only.
    body_states = {
        "tabletop": [
            0.4502381682395935,
            -0.00018729458679445088,
            0.04981956630945206,
            4.576544961309992e-05,
            6.625871901633218e-05,
            0.00010804960766108707,
            1.0,
            1.1924428690690547e-05,
            -1.429637563887809e-06,
            1.467365200369386e-05,
            -6.397750257747248e-05,
            -6.50076981401071e-05,
            1.7280726751778275e-05,
        ],
        "leg_0": [
            0.20037780702114105,
            0.2497314065694809,
            0.06175992265343666,
            -0.0011254178825765848,
            0.0023374748416244984,
            -0.02159397304058075,
            0.9997634291648865,
            -1.6388448784709908e-05,
            -1.4171300790621899e-05,
            1.121244622481754e-05,
            0.0007677273824810982,
            -0.00030270911520347,
            -0.000559599488042295,
        ],
        "leg_1": [
            0.7004305124282837,
            0.24985605478286743,
            0.06174546107649803,
            0.00014724522770848125,
            0.004038557410240173,
            -0.003728016745299101,
            0.999984860420227,
            -2.4383702111663297e-05,
            1.1920856195501983e-05,
            2.904296161432285e-05,
            -0.0017991932108998299,
            -0.00019456965674180537,
            -0.0013865531655028462,
        ],
        "leg_2": [
            0.20049886405467987,
            -0.25025174021720886,
            0.061701565980911255,
            1.2067464922438376e-05,
            -0.0007664944278076291,
            -0.0267998818308115,
            0.9996405839920044,
            -4.605117283063009e-06,
            8.108669135253876e-06,
            -2.5597316835046513e-06,
            -0.0009129770332947373,
            -0.0019593373872339725,
            -0.00031594757456332445,
        ],
        "leg_3": [
            0.6741756796836853,
            -0.2423037588596344,
            0.0927109494805336,
            0.006214355584233999,
            0.02311740070581436,
            0.00338996690697968,
            0.9997077584266663,
            0.00011645716585917398,
            -6.064250919735059e-05,
            -3.973059210693464e-05,
            0.0007024044170975685,
            9.30270180106163e-05,
            0.000230085919611156,
        ],
    }
    joint_positions = [
        -0.23772020637989044,
        0.7212110757827759,
        -0.21147285401821136,
        -0.8130278587341309,
        0.13107900321483612,
        1.4929075241088867,
        0.5414905548095703,
        0.4532274603843689,
        0.0005930474144406617,
        0.44908407330513,
        -0.4537576138973236,
        0.4533815383911133,
        -0.007939497008919716,
        0.44380342960357666,
        -0.4295189678668976,
    ]
    joint_velocities = [
        0.015436559915542603,
        0.002365708351135254,
        -0.031836479902267456,
        0.0003898143768310547,
        0.020633339881896973,
        -0.0008690357208251953,
        -0.007241964340209961,
        -0.0001233816146850586,
        3.486522473394871e-05,
        4.470348358154297e-06,
        -0.000406801700592041,
        -0.00018775463104248047,
        -0.0020438432693481445,
        -0.0018033385276794434,
        0.003470778465270996,
    ]
    turns = [37.7409782409668, 37.72620391845703, 37.75284194946289, 0.0]

    shaft_stage = Usd.Stage.Open(cfg.scene.leg_3.spawn.usd_path)
    table_stage = Usd.Stage.Open(cfg.scene.tabletop.spawn.usd_path)
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "guide"], False, True)
    shaft = cache.ComputeWorldBound(
        shaft_stage.GetPrimAtPath("/Leg/factory_nut_loose/shaft_collider")
    ).ComputeAlignedRange()
    stud = cache.ComputeWorldBound(
        table_stage.GetPrimAtPath("/Table/stud_0/bolt/factory_bolt_loose/collisions")
    ).ComputeAlignedRange()
    corners = list(itertools.product(*zip(shaft.GetMin(), shaft.GetMax())))
    stud_height = float(stud.GetMax()[2])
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
            if index < 3:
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
        controller.index = 3
        controller.pick = _LegPick(3)
        controller.pick._phase_index = next(
            index
            for index, phase in enumerate(controller.pick.phases)
            if phase.name == "release"
        )
        corners = torch.tensor(corners, device=env.device, dtype=torch.float32)
        checked_clearance = False
        released = cfg.gripper_closed_q + 0.9 * (
            cfg.gripper_open_q - cfg.gripper_closed_q
        )
        for step in range(500):
            action = controller.act(env)
            leg = env.scene["leg_3"].data.root_link_pose_w.torch
            top = env.scene["tabletop"].data.root_link_pose_w.torch
            if controller.last_phase.endswith("align_thread") and not checked_clearance:
                points = leg[:, None, :3] + torch.einsum(
                    "nij,kj->nki", quat_to_matrix(leg[:, 3:]), corners
                )
                local = torch.einsum(
                    "nji,nkj->nki",
                    quat_to_matrix(top[:, 3:]),
                    points - top[:, None, :3],
                )
                clearance = float(local[:, :, 2].min()) - stud_height
                assert clearance > 0.005, (step, clearance)
                checked_clearance = True
            env.step(action)
            leg = env.scene["leg_3"].data.root_link_pose_w.torch
            assert bool(torch.isfinite(leg).all())
            if controller.last_phase.endswith(("clear_stud", "align_thread", "_twist")):
                axis = quat_to_matrix(leg[:, 3:])[:, :, 2]
                delta = controller.servo.position(env) - leg[:, :3]
                sideways = delta - axis * (delta * axis).sum(-1, keepdim=True)
                assert float(sideways.norm()) < 0.005, (step, sideways.tolist())
            if (
                float(env.turns[0, 3]) > 1.0
                and controller.last_phase.endswith("release_regrip")
                and grasp_surface_width(env) >= released
            ):
                break
        else:
            pytest.fail("entry did not reach a physical turn and release")
        assert checked_clearance
        assert bool(env.attached[0, :3].all())
    finally:
        env.close()
