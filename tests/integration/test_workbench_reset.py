"""Packing starts from a supported physical scene (docs/02-tasks §14.3)."""

import math

import pytest
import torch


@pytest.mark.slow
def test_light_eggs_remain_on_staging_with_flexiv_robotiq_held_still():
    from control.cartesian import PoseServo
    from hardware.kinematics import quat_to_matrix
    from runtime.cfg import InstanceCfg
    from tasks.eggs.cfg import EggCartonCfg
    from tasks.eggs.env import EggCartonEnv

    cfg = EggCartonCfg(robot="flexiv_robotiq")
    InstanceCfg(num_envs=1, seed=7, physics_preset="precise").apply(cfg)
    env = EggCartonEnv(cfg)
    try:
        from deps import resolve_symbol

        model = resolve_symbol("NewtonManager")[0].get_model()
        masses = model.body_mass.numpy()
        measured = [
            float(masses[i])
            for i, name in enumerate(model.body_label)
            if "/Egg_" in name
        ]
        assert measured == pytest.approx([0.055] * 3)
        servo = PoseServo(env)
        start = servo.position(env).clone()
        rotation = servo.rotation(env).clone()
        for _ in range(120):
            env.step(servo.act(env, start, rotation, cfg.gripper_open_q))
        assert float((servo.position(env) - start).norm(dim=-1).max()) < 0.005
        for name in env.object_names:
            body = env.scene[name].data
            pose = body.root_link_pose_w.torch
            initial = torch.tensor(
                getattr(cfg.scene, name).init_state.pos, device=env.device
            )
            assert bool(torch.isfinite(pose).all())
            assert float((pose[:, :2] - initial[:2]).norm(dim=-1).max()) < 0.004
            assert bool((pose[:, 2] > 0.03).all())
            assert bool(
                (
                    quat_to_matrix(pose[:, 3:])[:, 2, 2] > math.cos(math.radians(15))
                ).all()
            )
            assert float(body.root_com_vel_w.torch[:, :3].norm(dim=-1).max()) < 0.005
    finally:
        env.close()


@pytest.mark.slow
def test_connected_fruit_settles_on_the_board_before_the_knife_moves():
    from control.cartesian import PoseServo
    from deps import resolve_symbol
    from runtime.cfg import InstanceCfg
    from tasks.fruit.cfg import SliceFruitCfg
    from tasks.fruit.env import SliceFruitEnv

    cfg = SliceFruitCfg()
    InstanceCfg(num_envs=1, seed=7, physics_preset="precise").apply(cfg)
    env = SliceFruitEnv(cfg)
    try:
        model = resolve_symbol("NewtonManager")[0].get_model()
        masses = model.body_mass.numpy()
        knife_id = next(
            i for i, name in enumerate(model.body_label) if name.endswith("/Knife")
        )
        assert float(masses[knife_id]) == pytest.approx(0.18)
        servo = PoseServo(env)
        position, rotation = servo.position(env).clone(), servo.rotation(env).clone()
        for _ in range(120):
            env.step(servo.act(env, position, rotation, cfg.gripper_open_q))
        for i in range(8):
            body = env.scene[f"piece_{i}"].data
            assert float(body.root_com_vel_w.torch[:, :3].norm(dim=-1).max()) < 0.005
            assert bool(torch.isfinite(body.root_link_pose_w.torch).all())
            assert bool((body.root_link_pose_w.torch[:, 2] > 0.025).all())
        assert not bool(env.cut.any())
    finally:
        env.close()


@pytest.mark.slow
def test_first_egg_lands_upright_after_a_physical_pick_and_release():
    from control.eggs import EggCartonScriptedController
    from runtime.cfg import InstanceCfg
    from tasks.eggs.cfg import EggCartonCfg
    from tasks.eggs.env import EggCartonEnv
    from tasks.eggs.mdp import packing_state

    cfg = EggCartonCfg()
    InstanceCfg(num_envs=1, seed=7, physics_preset="precise").apply(cfg)
    env = EggCartonEnv(cfg)
    try:
        controller = EggCartonScriptedController()
        start_z = float(env.scene["egg_0"].data.root_link_pose_w.torch[0, 2])
        highest = start_z
        for _ in range(600):
            env.step(controller.act(env))
            highest = max(
                highest, float(env.scene["egg_0"].data.root_link_pose_w.torch[0, 2])
            )
            if controller.egg >= 1:
                break
        assert controller.egg == 1
        assert highest - start_z > 0.1
        occupied, seated, _, _, speed = packing_state(env)
        assert int(occupied[0]) == int(seated[0]) == 1
        assert float(speed[0]) < cfg.success_max_object_speed
    finally:
        env.close()


@pytest.mark.slow
def test_threaded_bulb_remains_supported_during_open_hand_retreat():
    from control.cartesian import PoseServo
    from hardware.kinematics import quat_to_matrix
    from runtime.cfg import InstanceCfg
    from tasks.bulb.cfg import BulbCfg
    from tasks.bulb.env import BulbEnv

    cfg = BulbCfg()
    InstanceCfg(num_envs=1, seed=7, physics_preset="precise").apply(cfg)
    env = BulbEnv(cfg)
    try:
        # Exact measured state before the failing regrip retreat. Rounding its
        # micron-scale thread phase would create a different physical fixture.
        # This initial state is a regression fixture, not manipulation success.
        initial = torch.tensor(
            [
                [
                    0.49999797344207764,
                    0.12999150156974792,
                    0.029259374365210533,
                    0.00013865740038454533,
                    7.332379755098373e-05,
                    0.5474352240562439,
                    -0.8368480801582336,
                ]
            ],
            device=env.device,
        )
        joints = torch.tensor(
            [
                [
                    0.528215229511261,
                    0.34589049220085144,
                    -0.2540442943572998,
                    -2.3400094509124756,
                    0.2093551754951477,
                    2.672567129135132,
                    2.551405668258667,
                    0.03999866917729378,
                    0.03999822959303856,
                ]
            ],
            device=env.device,
        )
        bulb = env.scene["bulb"]
        bulb.write_root_link_pose_to_sim_index(root_pose=initial)
        bulb.write_root_link_velocity_to_sim_index(
            root_velocity=torch.zeros((1, 6), device=env.device)
        )
        env.scene["robot"].write_joint_state_to_sim_index(
            position=joints, velocity=torch.zeros_like(joints)
        )
        env.sim.forward()
        servo = PoseServo(env)
        position, rotation = servo.position(env).clone(), servo.rotation(env).clone()
        start = position.clone()
        for step in range(180):
            position = start.clone()
            position[:, 2] += max(0.0, min((step - 15) / 50, 1.0)) * 0.08
            env.step(servo.act(env, position, rotation, cfg.gripper_open_q))
            pose = bulb.data.root_link_pose_w.torch
            assert float((pose[:, :3] - initial[:, :3]).norm(dim=-1).max()) < 0.0003
            assert bool(
                (quat_to_matrix(pose[:, 3:])[:, 2, 2] > math.cos(math.radians(2))).all()
            )
    finally:
        env.close()


@pytest.mark.slow
def test_robotiq_third_egg_clears_support_and_survives_transport():
    from control.eggs import _EggPick
    from hardware.kinematics import quat_to_matrix
    from runtime.cfg import InstanceCfg
    from tasks.eggs.cfg import EggCartonCfg
    from tasks.eggs.env import EggCartonEnv

    cfg = EggCartonCfg(robot="franka_robotiq")
    InstanceCfg(num_envs=1, seed=7, physics_preset="precise").apply(cfg)
    env = EggCartonEnv(cfg)
    try:
        from deps import resolve_symbol
        from deps.newton_contact import contact_dimensions

        model = resolve_symbol("NewtonManager")[0].get_model()
        eggs = [
            i
            for i, label in enumerate(model.shape_label)
            if "/Egg_" in label and label.endswith("/collision")
        ]
        assert len(eggs) == 3
        assert (contact_dimensions()[eggs] == cfg.contact_condim).all()
        assert model.shape_material_mu_rolling.numpy()[eggs].tolist() == pytest.approx(
            [cfg.contact_mu_rolling] * 3
        )
        # Measured approach fixture from the failed third pick; all subsequent
        # motion is produced by arm/gripper actions and ordinary contact.
        joints = torch.tensor(
            [
                [
                    0.06448650360107422,
                    0.32688474655151367,
                    0.006605716422200203,
                    -2.177237033843994,
                    -0.0028920385520905256,
                    2.5052051544189453,
                    0.9258007407188416,
                    0.03476513922214508,
                    0.0001520915684523061,
                    0.03500417247414589,
                    -0.033961065113544464,
                    0.034764524549245834,
                    0.00014999487029854208,
                    0.03500515967607498,
                    -0.033984195441007614,
                ]
            ],
            device=env.device,
        )
        poses = torch.tensor(
            [
                [
                    0.47555965185165405,
                    0.14946717023849487,
                    0.02685791440308094,
                    -0.2808392345905304,
                    0.1269754022359848,
                    -0.9472610950469971,
                    0.08776775002479553,
                ],
                [
                    0.5302304029464722,
                    0.1491122990846634,
                    0.027987990528345108,
                    -0.22375306487083435,
                    0.11218563467264175,
                    0.024901321157813072,
                    0.9678476452827454,
                ],
                [
                    0.6205267906188965,
                    -0.22050701081752777,
                    0.0336955301463604,
                    0.03179430589079857,
                    0.03778805583715439,
                    0.01217450201511383,
                    0.9987056255340576,
                ],
            ],
            device=env.device,
        )
        env.scene["robot"].write_joint_position_to_sim_index(position=joints)
        env.scene["carton"].write_joint_position_to_sim_index(
            position=torch.tensor([[-2.356198787689209]], device=env.device)
        )
        for i, name in enumerate(env.object_names):
            env.scene[name].write_root_link_pose_to_sim_index(
                root_pose=poses[i : i + 1]
            )
            env.scene[name].write_root_link_velocity_to_sim_index(
                root_velocity=torch.zeros((1, 6), device=env.device)
            )
        env.scene["robot"].write_root_link_pose_to_sim_index(
            root_pose=torch.tensor(
                [
                    [
                        3.725290298461914e-9,
                        3.4924596548080444e-10,
                        -1.4901161193847656e-8,
                        0,
                        0,
                        0,
                        1,
                    ]
                ],
                device=env.device,
            )
        )
        env.scene["carton"].write_root_link_pose_to_sim_index(
            root_pose=torch.tensor([[0.5, 0.12, 0, 0, 0, 0, 1]], device=env.device)
        )
        env.sim.forward()
        env.select_egg(2)
        controller = _EggPick(gravity_compensation=True)
        highest = 0.0
        egg = env.scene["egg_2"]
        trace = []
        for step in range(420):
            env.step(controller.act(env))
            highest = max(highest, float(egg.data.root_link_pose_w.torch[0, 2]))
            if step % 30 == 0:
                trace.append(
                    (
                        step,
                        controller.last_phase,
                        cfg.grasp_z_offset,
                        egg.data.root_link_pose_w.torch.tolist(),
                        controller._gripper_width.tolist(),
                    )
                )

        pose = egg.data.root_link_pose_w.torch
        assert controller.finished, trace
        assert highest > 0.15, trace
        assert (
            float((pose[:, :2] - env.reference_reset_pos[:, :2]).norm(dim=-1).max())
            < cfg.seat_xy_tolerance
        )
        assert cfg.seat_z_range[0] < float(pose[0, 2]) < cfg.seat_z_range[1]
        assert abs(float(quat_to_matrix(pose[:, 3:])[0, 2, 2])) > math.cos(
            math.radians(cfg.egg_tilt_max_deg)
        )
        assert (
            float(egg.data.root_com_vel_w.torch[:, :3].norm(dim=-1).max())
            < cfg.success_max_object_speed
        )
    finally:
        env.close()


@pytest.mark.slow
@pytest.mark.parametrize("profile", ["franka_panda", "franka_robotiq"])
def test_bulb_reset_starts_supported_without_a_free_fall(profile):
    from control.cartesian import PoseServo
    from hardware.kinematics import quat_to_matrix
    from runtime.cfg import InstanceCfg
    from tasks.bulb.cfg import BulbCfg
    from tasks.bulb.env import BulbEnv

    cfg = BulbCfg(robot=profile)
    InstanceCfg(num_envs=1, seed=7, physics_preset="precise").apply(cfg)
    env = BulbEnv(cfg)
    try:
        env.reset()
        bulb = env.scene["bulb"]
        initial = bulb.data.root_link_pose_w.torch.clone()
        servo = PoseServo(env)
        target, rotation = servo.position(env).clone(), servo.rotation(env).clone()
        for _ in range(60):
            env.step(servo.act(env, target, rotation, cfg.gripper_open_q))
            pose = bulb.data.root_link_pose_w.torch
            assert float((pose[:, :3] - initial[:, :3]).norm(dim=-1).max()) < 0.0005
            assert bool(
                (quat_to_matrix(pose[:, 3:])[:, 2, 2] > math.cos(math.radians(2))).all()
            )
    finally:
        env.close()
