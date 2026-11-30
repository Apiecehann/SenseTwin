"""Task controllers respect physical transition boundaries (docs/06-control §7)."""

import math
from itertools import pairwise
from types import SimpleNamespace as N

import torch

from control.cartesian import wrist_near_limit
from control.fruit import SliceFruitScriptedController
from control.ikea import _LegPick


def asset(pose):
    return N(
        data=N(root_link_pose_w=N(torch=torch.tensor([pose], dtype=torch.float32)))
    )


def test_wrist_limit_checks_both_ends_and_each_world():
    data = N(
        joint_pos=N(torch=torch.tensor([[0.0, 0.0], [0.0, 2.8]])),
        joint_pos_limits=N(torch=torch.tensor([[[-3.0, 3.0], [-3.0, 3.0]]] * 2)),
    )
    env = N(scene={"robot": N(data=data)}, arm_joint_ids=(0, 1))
    assert wrist_near_limit(env)
    data.joint_pos.torch[1, 1] = -2.8
    assert wrist_near_limit(env)
    data.joint_pos.torch[1, 1] = 1.0
    assert not wrist_near_limit(env)


def test_later_leg_grasps_use_that_legs_rotation_and_axis():
    env = N(
        scene={"leg_2": asset((1.0, 2.0, 3.0, 0.0, math.sin(0.1), 0.0, math.cos(0.1)))}
    )
    pick = _LegPick(2)
    rotation = pick._object_rotations(env, "target_slot")
    point = pick._object_axis_point(env, "target_slot", 0.3)
    torch.testing.assert_close(
        rotation[0, :, 2], torch.tensor([math.sin(0.2), 0.0, math.cos(0.2)])
    )
    torch.testing.assert_close(
        point, torch.tensor([[1.0 + 0.3 * math.tan(0.2), 2.0, 3.3]])
    )


class Servo:
    def position(self, env):
        return torch.tensor([[0.0, 0.0, 0.2]])

    def rotation(self, env):
        return torch.eye(3).unsqueeze(0)

    def act(self, env, target, rotation, width):
        return target.clone(), rotation.clone(), width


def test_soft_twist_waits_for_clearance_and_does_not_integrate_grasp_slip(monkeypatch):
    import control.audio_soft as module

    monkeypatch.setattr(module, "PoseServo", lambda *args, **kwargs: Servo())
    env = N(
        device="cpu",
        cfg=N(interaction="soft_twist", gripper_closed_q=0.018),
        scene={"specimen": asset((0.5, -0.13, 0.04, 0, 0, 0, 1))},
        soft_metrics=torch.zeros((1, 13)),
    )
    controller = module.AudioSoftController()
    controller.pick = N(phase="lift")
    first, rotation, _ = controller.act(env)
    # A commanded lift alone must not trigger rotation.
    for _ in range(300):
        target, rotation, _ = controller.act(env)
    assert controller.phase == "lift_clear"
    torch.testing.assert_close(rotation, torch.eye(3)[None])
    # Simulated object slip cannot move the frozen hand target.
    pose = env.scene["specimen"].data.root_link_pose_w.torch
    pose[:, 0] += 0.04
    target, _, _ = controller.act(env)
    torch.testing.assert_close(target, first)
    pose[:, :3] = torch.tensor([[0.5, -0.07, 0.17]])
    controller.act(env)
    assert controller.phase == "twist"
    _, rotation, _ = controller.act(env)
    assert rotation[0, 0, 2] > 0


def test_filling_clears_the_outlet_rim_before_horizontal_transport(monkeypatch):
    import control.audio_contents as module

    class Scene(dict):
        env_origins = torch.zeros((1, 3))

    monkeypatch.setattr(module, "PoseServo", lambda *args, **kwargs: Servo())
    env = N(
        device="cpu",
        cfg=N(interaction="fill", gripper_closed_q=0.028),
        scene=Scene(specimen=asset((0.45, -0.17, 0.045, 0, 0, 0, 1))),
    )
    controller = module.AudioContentsController()
    controller.pick = N(phase="lift")
    for _ in range(200):
        target, rotation, _ = controller.act(env)
    assert controller.phase == "raise"
    torch.testing.assert_close(target[:, :2], Servo().position(env)[:, :2])
    env.scene["specimen"].data.root_link_pose_w.torch[:, 2] = 0.34
    controller.act(env)
    target, rotation, _ = controller.act(env)
    assert controller.phase == "align"
    torch.testing.assert_close(target[:, :2], torch.tensor([[0.05, 0.23]]))
    torch.testing.assert_close(rotation, torch.eye(3)[None])


def test_unfolding_keeps_the_clip_above_the_sheet_until_it_returns(monkeypatch):
    import control.audio_soft as module

    monkeypatch.setattr(module, "PoseServo", lambda *args, **kwargs: Servo())
    env = N(
        device="cpu",
        cfg=N(interaction="sheet_fold", gripper_closed_q=0.018),
        scene={"specimen": asset((0.5, -0.13, 0.04, 0, 0, 0, 1))},
    )
    controller = module.AudioSoftController()
    controller.pick = N(phase="lift")
    controller.act(env)
    pose = env.scene["specimen"].data.root_link_pose_w.torch
    pose[:, 2] = 0.105
    controller.act(env)
    assert controller.phase == "fold"
    pose[:, 1] = 0.05
    controller.act(env)
    assert controller.phase == "unfold"
    for _ in range(400):
        raised_target, _, _ = controller.act(env)
    assert controller.phase == "unfold"
    pose[:, 1] = -0.13
    controller.act(env)
    assert controller.phase == "lower"
    target, _, _ = controller.act(env)
    assert target[0, 2] < raised_target[0, 2]


def test_knife_cannot_lift_with_only_one_finger_in_contact():
    env = N(
        device="cpu",
        num_envs=1,
        cfg=N(gripper_closed_q=0.001, gripper_open_q=0.04),
        scene={"knife": asset((0.5, 0.0, 0.05, 0.0, 0.0, 0.0, 1.0))},
        jaw_forces=lambda: torch.tensor([[2.0, 0.0]]),
    )
    controller = SliceFruitScriptedController()
    controller.servo = Servo()
    controller.rotation = torch.eye(3)[None]
    controller.tick = 359
    controller.act(env)
    assert controller.tick == 359
    env.jaw_forces = lambda: torch.tensor([[2.0, 2.0]])
    controller.act(env)
    assert controller.tick == 360


def test_knife_waits_above_the_cut_until_its_measured_pose_arrives():
    from control.fruit_geometry import blade_frame

    env = N(
        device="cpu",
        num_envs=1,
        cfg=N(gripper_closed_q=0.001, gripper_open_q=0.04, board_top=0.025),
        scene={"knife": asset((0.7, 0.0, 0.2, 0.0, 0.0, 0.0, 1.0))},
        edge_local=torch.zeros(1, 3),
        cut=torch.zeros(1, 7, dtype=torch.bool),
        plane_aim=lambda index: torch.tensor([[0.5, 0.0, 0.05]]),
    )
    controller = SliceFruitScriptedController()
    controller.servo = Servo()
    controller.rotation = torch.eye(3)[None]
    controller.knife_rotation = blade_frame(torch.tensor([[1.0, 0.0, 0.0]]))
    controller.tick = 480
    controller.slice_index = 0
    controller.stroke_tick = 199
    controller.act(env)
    assert controller.stroke_tick == 199
    assert controller.last_phase == "slice_0_approach"


def test_a_cut_withdraws_and_object_motion_does_not_steer_the_embedded_blade():
    aim = torch.tensor([[0.5, 0.0, 0.08]])
    env = N(
        device="cpu",
        num_envs=1,
        cfg=N(gripper_closed_q=0.001, gripper_open_q=0.04, board_top=0.025),
        scene={
            "knife": asset((0.5, 0.0, 0.05, 0.0, 0.0, 0.0, 1.0)),
            "piece_1": asset((0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0)),
            "piece_7": asset((0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0)),
        },
        edge_local=torch.tensor([[0.1, 0.0, 0.0]]),
        cut=torch.zeros(1, 7, dtype=torch.bool),
        plane_aim=lambda index: aim,
    )
    c = SliceFruitScriptedController()
    c.servo = Servo()
    c.tick = 480
    c.act(env)
    env.cut[0, 0] = True
    first, orientation, _ = c.act(env)
    aim[:] = torch.tensor([[0.2, 0.3, 0.06]])
    env.scene["piece_1"].data.root_link_pose_w.torch[:, 3:] = torch.tensor(
        [0.0, 0.0, math.sqrt(0.5), math.sqrt(0.5)]
    )
    for _ in range(90):
        lifted, after, _ = c.act(env)
    torch.testing.assert_close(lifted[:, :2], first[:, :2])
    torch.testing.assert_close(after, orientation)
    assert float(lifted[0, 2] - first[0, 2]) > 0.08
    assert c.slice_index == 0  # Time alone cannot start the lateral traverse.
    env.scene["knife"].data.root_link_pose_w.torch[:, 2] = 0.11
    c.act(env)
    assert c.slice_index == 6


def test_regrip_slows_before_contact_and_never_overshoots_the_endpoint():
    from control.cartesian import regrip_width

    widths = [regrip_width(0.04, 0.017, 0.022, i) for i in range(261)]
    assert all(a >= b for a, b in pairwise(widths))
    assert widths[-1] == 0.017
    touching = [a - b for a, b in pairwise(widths) if a < 0.023]
    assert max(touching) <= 0.00005001


def test_open_hand_regrips_the_tilted_shaft_axis():
    from control.cartesian import axial_grasp_target

    body = torch.tensor([[1.0, 2.0, 3.0, 0.0, math.sin(0.1), 0.0, math.cos(0.1)]])
    hand = torch.diag(torch.tensor([1.0, -1.0, -1.0])).unsqueeze(0)
    point, rotation = axial_grasp_target(body, hand, torch.tensor([0.3]))
    axis = torch.tensor([[math.sin(0.2), 0.0, math.cos(0.2)]])
    torch.testing.assert_close(point, body[:, :3] + 0.3 * axis)
    torch.testing.assert_close(rotation[:, :, 2], -axis)
    torch.testing.assert_close(
        rotation.transpose(1, 2) @ rotation, torch.eye(3).unsqueeze(0)
    )
    torch.testing.assert_close(torch.linalg.det(rotation), torch.ones(1))


def test_tilted_cut_stays_in_plane_and_lowest_blade_edge_has_requested_clearance():
    from control.fruit_geometry import blade_frame, edge_target

    normal = torch.tensor([[0.8, 0.0, -0.6], [0.0, -0.6, 0.8]])
    rotation = blade_frame(normal)
    torch.testing.assert_close(rotation[:, :, 2], normal)
    torch.testing.assert_close(
        rotation.transpose(1, 2) @ rotation, torch.eye(3).expand(2, -1, -1)
    )
    torch.testing.assert_close(torch.linalg.det(rotation), torch.ones(2))
    edge = torch.tensor([[0.0, -0.015, 0.0], [0.07, -0.079, 0.0], [0.20, -0.13, 0.0]])
    aim = torch.tensor([[0.5, 0.1, 0.05], [0.6, 0.2, 0.06]])
    height = torch.tensor([-0.014, -0.015])
    root = edge_target(aim, rotation, edge, height)
    world = root[:, None, :] + torch.einsum("nij,kj->nki", rotation, edge)
    torch.testing.assert_close(world[:, :, 2].min(-1).values, aim[:, 2] + height)
    torch.testing.assert_close(
        ((world - aim[:, None]) * normal[:, None]).sum(-1),
        torch.zeros(2, 3),
        atol=1e-7,
        rtol=0,
    )


def test_bulb_unwind_waits_for_measured_clearance_and_regrip_waits_for_descent():
    from control.bulb import BulbScriptedController

    env = N(
        device="cpu",
        cfg=N(
            meta=N(task_id="OSL-Bulb-Warp-v0"),
            seat_z=0.027,
            minimum_thread_turn=6.28,
            gripper_closed_q=0.017,
            gripper_open_q=0.04,
        ),
        scene={
            "bulb": asset((0.5, 0.1, 0.032, 0.0, 0.0, 0.0, 1.0)),
            "socket": asset((0.5, 0.1, 0.0, 0.0, 0.0, 0.0, 1.0)),
        },
        _thread_turn=torch.tensor([1.0]),
    )
    c = BulbScriptedController()
    c.servo = Servo()
    c.unwind_position = c.servo.position(env)
    c.unwind_rotation = torch.eye(3).unsqueeze(0)
    c.base_rotation = c.unwind_rotation.clone()
    c.return_rotation = c.base_rotation.clone()
    c.return_position = torch.tensor([[0.0, 0.0, 0.1]])
    c.surface_width = 0.018
    c.open_ticks = 29
    c.step_index = 209
    target, rotation, width = c.act(env)
    assert c.step_index == 209
    assert width < 0.04
    torch.testing.assert_close(target, c.unwind_position)
    for _ in range(20):
        c.act(env)
    assert c.step_index > 209
    c.step_index = 270
    target, rotation, width = c.act(env)
    assert c.step_index == 270
    assert c.last_phase == "clear_bulb"
    assert width == 0.04
    torch.testing.assert_close(target[:, 2], torch.tensor([0.28]))
    torch.testing.assert_close(rotation, c.unwind_rotation)
    c.step_index = 500
    target, rotation, width = c.act(env)
    assert c.step_index == 500
    assert c.last_phase == "return_to_bulb"
    assert width == 0.04
    torch.testing.assert_close(target, c.return_position)


def test_captured_screw_grasp_rotates_offset_about_the_socket_axis():
    from control.cartesian import captured_upright_target

    body = torch.tensor([[0.5, 0.1, 0.03, 0.0, 0.0, 0.0, 1.0]])
    offset = torch.tensor([[0.01, 0.0, 0.10]])
    grip = torch.diag(torch.tensor([1.0, -1.0, -1.0])).unsqueeze(0)
    target, rotation = captured_upright_target(
        body,
        torch.tensor([[0.5, 0.1]]),
        torch.tensor([-math.pi / 2]),
        offset,
        grip,
        0.0003,
    )
    torch.testing.assert_close(target, torch.tensor([[0.5, 0.09, 0.1297]]))
    torch.testing.assert_close(rotation[:, :, 2], torch.tensor([[0.0, 0.0, -1.0]]))
    # Object orientation feedback cannot silently recapture a different grasp.
    body[:, 3:] = torch.tensor([0.2, 0.0, 0.0, math.sqrt(0.96)])
    again, _ = captured_upright_target(
        body,
        torch.tensor([[0.5, 0.1]]),
        torch.tensor([-math.pi / 2]),
        offset,
        grip,
        0.0003,
    )
    torch.testing.assert_close(again, target)


def test_robotiq_egg_close_cannot_lift_while_early_contact_truncates_width():
    from control.eggs import _EggPick

    c = _EggPick()
    close = next(p for p in c.phases if p.name == "close")
    c._phase_index = c.phases.index(close)
    c._phase_goal = torch.zeros((1, 3))
    c._phase_steps = close.hold_steps + 50
    c._grasped = torch.ones(1, dtype=torch.bool)
    c._wait_for_width = True
    c.gripper_action = N(closed_width=0.018)
    c._gripper_width = torch.tensor([0.02155])
    c._advance_if_done(close, torch.zeros((1, 3)))
    assert c.phase == "close"
    c._gripper_width[:] = 0.018
    c._advance_if_done(close, torch.zeros((1, 3)))
    assert c.phase == "lift"


def test_crumple_probe_can_reach_a_flattened_sheet_without_crossing_its_support(
    monkeypatch,
):
    import control.audio_soft as module

    class Scene(dict):
        env_origins = torch.zeros((1, 3))

    env = N(
        device="cpu",
        cfg=N(interaction="sheet_crumple", gripper_closed_q=0.028),
        scene=Scene(specimen=asset((0.5, 0.08, 0.078, 0, 0, 0, 1))),
        rest_particles=torch.tensor([[0.5, 0.08, 0.048]]),
        soft_metrics=torch.zeros((1, 13)),
    )
    monkeypatch.setattr(
        module,
        "held_pose_target",
        lambda servo, env, body, goal, rotation: (goal, rotation),
    )
    controller = module.AudioSoftController()
    controller.servo = N(act=lambda env, goal, rotation, width: goal)
    controller.start = torch.tensor([[0.5, 0.08, 0.078]])
    controller.height = controller.start[:, 2].clone()
    controller.phase = "descend"
    for _ in range(200):
        goal = controller.act(env)
    # The 60 mm tool reaches sheet particles resting 1.5 mm above the board,
    # but its commanded lower face must remain above the 20 mm board surface.
    bottom = float(goal[0, 2]) - 0.03
    assert 0.020 < bottom < 0.0215
    assert controller.phase == "descend"
    env.soft_metrics[0, 10] = 0.11
    controller.act(env)
    assert controller.phase == "load"
