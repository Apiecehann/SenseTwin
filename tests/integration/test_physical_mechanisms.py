"""Independent dynamical checks for the new physical mechanisms (docs/02-tasks §15)."""

import pytest
import torch

pytestmark = pytest.mark.slow


@pytest.mark.parametrize("friction,mass", [(0.2, 0.15), (0.6, 0.15), (0.35, 0.30)])
def test_pushing_friction_predicts_free_sliding_stop_distance(friction, mass):
    from tasks.push.cfg import PushCfg
    from tasks.push.env import PushEnv
    from runtime.cfg import InstanceCfg
    from control.cartesian import PoseServo

    cfg = PushCfg(friction=friction, block_mass=mass)
    InstanceCfg(num_envs=1, seed=7).apply(cfg)
    env = PushEnv(cfg)
    try:
        servo = PoseServo(env)
        target = servo.position(env).clone()
        rotation = servo.rotation(env).clone()
        for _ in range(30):
            env.step(servo.act(env, target, rotation, cfg.gripper_open_q))
        from deps import NewtonManager

        model = NewtonManager.get_model()
        body = next(
            i
            for i, label in enumerate(model.body_label)
            if label.endswith("/PushBlock")
        )
        assert float(model.body_mass.numpy()[body]) == pytest.approx(mass)
        block = env.scene["block"]
        start = block.data.root_link_pose_w.torch[:, :3].clone()
        velocity = torch.tensor([[0.3, 0, 0, 0, 0, 0]], device=env.device)
        block.write_root_link_velocity_to_sim_index(root_velocity=velocity)
        for _ in range(20):
            env.step(servo.act(env, target, rotation, cfg.gripper_open_q))
        displacement = float(block.data.root_link_pose_w.torch[0, 0] - start[0, 0])
        expected = 0.3**2 / (2 * friction * 9.81)
        assert displacement == pytest.approx(expected, rel=0.20, abs=0.001)
        assert float(block.data.root_com_vel_w.torch[0, :3].norm()) < 0.005
        assert not env.episode_log
    finally:
        env.close()


@pytest.mark.parametrize("solver_refinement", [1, 2])
def test_button_returns_under_its_passive_spring_without_hand_contact(
    solver_refinement,
):
    from tasks.button.cfg import ButtonCfg
    from tasks.button.env import ButtonEnv
    from runtime.cfg import InstanceCfg
    from control.cartesian import PoseServo

    cfg = ButtonCfg()
    InstanceCfg(num_envs=1, seed=7).apply(cfg)
    cfg.sim.physics.num_substeps *= solver_refinement
    env = ButtonEnv(cfg)
    try:
        servo = PoseServo(env)
        target = servo.position(env).clone()
        rotation = servo.rotation(env).clone()
        q = torch.tensor([[-0.015]], device=env.device)
        env.scene["button"].write_joint_state_to_sim(q, torch.zeros_like(q))
        samples = []
        for _ in range(90):
            env.step(servo.act(env, target, rotation, cfg.gripper_open_q))
            samples.append(float(env.scene["button"].data.joint_pos.torch[0, 0]))
        # Independent static force balance: k * |q| = m * g.
        assert samples[-1] == pytest.approx(-0.02 * 9.81 / 180, abs=0.0002)
        assert max(samples[:30]) > -0.003
        assert not bool(
            env.pressed.any()
        ), "brief initial deflection is not a held press"
        assert not env.episode_log
        assert float(env.jaw_forces().max()) < 0.2
    finally:
        env.close()


@pytest.mark.parametrize("solver_refinement", [1, 2])
def test_peg_hole_has_a_real_floor_and_blocks_an_offset_peg(solver_refinement):
    from tasks.peg.cfg import PegCfg
    from tasks.peg.env import PegEnv
    from runtime.cfg import InstanceCfg
    from control.cartesian import PoseServo

    cfg = PegCfg()
    InstanceCfg(num_envs=1, seed=7).apply(cfg)
    cfg.sim.physics.num_substeps *= solver_refinement
    env = PegEnv(cfg)
    try:
        servo = PoseServo(env)
        target = servo.position(env).clone()
        target[:, 0] = 0.2
        target[:, 2] = 0.55
        rotation = servo.rotation(env).clone()
        # Offset above the solid annulus: an invisible or convexified socket
        # would fail one of these two independent height checks.
        for offset, low, high in ((0.025, 0.075, 0.12), (0, 0.047, 0.054)):
            env.reset()
            pose = torch.tensor(
                [[0.5 + offset, 0.10, 0.10, 0, 0, 0, 1]], device=env.device
            )
            peg = env.scene["peg"]
            peg.write_root_link_pose_to_sim_index(root_pose=pose)
            peg.write_root_link_velocity_to_sim_index(
                root_velocity=torch.zeros((1, 6), device=env.device)
            )
            for _ in range(10):
                env.step(servo.act(env, target, rotation, cfg.gripper_open_q))
            height = float(peg.data.root_link_pose_w.torch[0, 2])
            assert low < height < high, (offset, height)
    finally:
        env.close()


def test_unpowered_drawer_velocity_decays_instead_of_coasting():
    from tasks.drawer.cfg import DrawerCfg
    from tasks.drawer.env import DrawerEnv
    from runtime.cfg import InstanceCfg
    from control.cartesian import PoseServo

    cfg = DrawerCfg()
    InstanceCfg(num_envs=1, seed=7).apply(cfg)
    env = DrawerEnv(cfg)
    try:
        servo = PoseServo(env)
        target = servo.position(env).clone()
        rotation = servo.rotation(env).clone()
        drawer = env.scene["drawer"]
        q = torch.tensor([[-0.06]], device=env.device)
        v = torch.tensor([[-0.03]], device=env.device)
        drawer.write_joint_state_to_sim(q, v)
        for _ in range(15):
            env.step(servo.act(env, target, rotation, cfg.gripper_open_q))
        assert abs(float(drawer.data.joint_vel.torch[0, 0])) < 0.001
        assert -0.07 < float(drawer.data.joint_pos.torch[0, 0]) < -0.06
        assert not bool(env.opened.any())
    finally:
        env.close()


def test_push_reaches_upright_clearance_before_starting_descent():
    from control.push import PushScriptedController
    from hardware.kinematics import orientation_error
    from runtime.cfg import InstanceCfg
    from tasks.push.cfg import PushCfg
    from tasks.push.env import PushEnv

    cfg = PushCfg()
    InstanceCfg(num_envs=1, seed=8).apply(cfg)
    env = PushEnv(cfg)
    try:
        controller = PushScriptedController()
        for step in range(400):
            action = controller.act(env)
            if controller.phase == "descend":
                target = controller.initial.clone()
                target[:, 1] -= 0.06
                target[:, 2] = 0.19
                assert float((controller.servo.position(env) - target).norm()) < 0.005
                assert (
                    float(
                        orientation_error(
                            controller.servo.rotation(env), controller.rotation
                        ).norm()
                    )
                    < 0.02
                )
                break
            env.step(action)
        else:
            pytest.fail("did not reach safe descent clearance")
    finally:
        env.close()


def test_button_static_finger_load_balances_spring_and_plunger_weight():
    import warp as wp
    from control.button import ButtonScriptedController
    from runtime.cfg import InstanceCfg
    from tasks.button.cfg import ButtonCfg
    from tasks.button.env import ButtonEnv
    from tasks.mdp.force import jaw_body_indices

    cfg = ButtonCfg()
    InstanceCfg(num_envs=1, seed=7).apply(cfg)
    env = ButtonEnv(cfg)
    try:
        controller = ButtonScriptedController()
        for _ in range(500):
            env.step(controller.act(env))
            if float(env.scene["button"].data.joint_pos.torch[0, 0]) < -0.013:
                break
        else:
            pytest.fail("button did not enter the calibration travel")
        target = controller.servo.position(env).clone()
        rotation = controller.servo.rotation(env).clone()
        measured = []
        predicted = []
        for tick in range(45):
            env.step(controller.servo.act(env, target, rotation, cfg.gripper_closed_q))
            if tick >= 30:
                q = float(env.scene["button"].data.joint_pos.torch[0, 0])
                speed = float(env.scene["button"].data.joint_vel.torch[0, 0])
                assert abs(speed) < 0.001
                forces = wp.to_torch(env.contact_force_warps())[
                    :, jaw_body_indices(env)
                ]
                measured.append(float(forces[0, :, 2].sum()))
                predicted.append(-180 * q - 2 * speed - 0.02 * 9.81)
        # Upward contact reaction on the fingers balances the downward
        # finger load on the passive plunger; internal finger forces cancel.
        assert sum(measured) / len(measured) == pytest.approx(
            sum(predicted) / len(predicted), rel=0.10, abs=0.1
        )
    finally:
        env.close()


@pytest.mark.parametrize("solver_refinement", [1, 2])
def test_released_original_thread_stays_supported_without_a_weld(solver_refinement):
    from control.cartesian import PoseServo
    from runtime.cfg import InstanceCfg
    from tasks.thread.cfg import ThreadCycleCfg
    from tasks.thread.env import ThreadCycleEnv
    from tasks.thread.mdp import measured

    cfg = ThreadCycleCfg()
    InstanceCfg(num_envs=1, seed=7).apply(cfg)
    cfg.sim.physics.num_substeps *= solver_refinement
    # Measured open-hand retention pose from the seed-7 advance cycle.
    # These writes initialize an isolated fixture, not a rollout controller.
    cfg.scene.leg_0.init_state.pos = (0.1998357624, 0.2501249313, 0.0705777481)
    cfg.scene.leg_0.init_state.rot = (
        0.0006123399,
        -0.0002700264,
        0.9643163681,
        0.2647517920,
    )
    cfg.scene.tabletop.init_state.pos = (0.4499968290, 0.0000116773, 0.0498796217)
    cfg.scene.tabletop.init_state.rot = (
        -0.0000206582,
        -0.0000206621,
        -0.0000227464,
        1.0,
    )
    env = ThreadCycleEnv(cfg)
    try:
        assert not hasattr(env, "welds")
        servo = PoseServo(env)
        target = servo.position(env).clone()
        rotation = servo.rotation(env).clone()
        initial = measured(env)[0][:, 2].clone()
        for _ in range(90):
            env.step(servo.act(env, target, rotation, cfg.gripper_open_q))
            delta, orientation, _, velocity = measured(env)
            assert bool(torch.isfinite(delta).all())
            assert float((delta[:, 2] - initial).abs().max()) < 0.0007
            assert float(orientation[0, 2, 2]) > 0.996
            assert float(env.jaw_forces().max()) < 0.2
            assert float(env.hand_forces().max()) < 0.2
        assert float(velocity[0, :3].norm()) < 0.002
        assert not env.episode_log, "passive support cannot complete a thread cycle"
    finally:
        env.close()
