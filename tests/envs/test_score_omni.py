"""Observable progress with no controller or scripted phase changes."""

from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch

from sensetwin.envs.sim2real_bench import benchmark_scoring as scoring
from sensetwin.envs.sim2real_bench.benchmark_state import BenchTaskContext
from sensetwin.envs.sim2real_bench.sim26_tasks_omni import (
    get_omni_sim26_tasks,
)
from sensetwin.envs.sim2real_bench.task_kit import obj_pos, quat_rotate_vec
from sensetwin.robots.robotiq import angle_for_width


class Prop:
    def __init__(self, pose, origins):
        self.pose = torch.tensor(pose, dtype=torch.float32).repeat(2, 1)
        self.pose[:, :3] += origins
        self.data = NS(root_link_pose_w=NS(torch=self.pose))

    def write_root_pose_to_sim_index(self, root_pose, env_ids):
        self.pose[env_ids] = root_pose

    def write_root_velocity_to_sim_index(self, root_velocity, env_ids):
        assert root_velocity.shape == (1, 6)
        assert env_ids.tolist() == [1]


class Scene(dict):
    env_origins = torch.tensor([[0., 0., 0.], [2., 3., 0.]])


class Arm:
    def __init__(self, single):
        self.positions = torch.zeros((2, 3))
        self.joints = torch.zeros((2, 1))
        self.robot = NS(data=NS(joint_pos=NS(torch=self.joints)))
        if single:
            self.driver_ids = [0]
        else:
            self.finger_ids = [0]

    def tool_pos(self):
        return self.positions

    def move(self, target, width=0.01):
        self.positions[1] = torch.tensor(target) + Scene.env_origins[1]
        if hasattr(self, "driver_ids"):
            width = angle_for_width(width)
        self.joints[1] = width


def episode(index):
    task = get_omni_sim26_tasks()[index - 1]
    spec = task.sample_episode(np.random.default_rng(2), 1, 2)
    scene = Scene()
    for key, pose in spec.entity_poses.items():
        scene[key] = Prop(pose, scene.env_origins)
    arm = Arm(True) if index <= 3 else NS(left=Arm(False), right=Arm(False))
    events = []
    ctx = BenchTaskContext(
        scene=scene, task=task, ep_spec=spec, env_id=1, device="cpu",
        dt=1 / 30, servo=arm, phase="init", pair_forces={},
        emit=lambda energy, event: events.append(event), events=events,
    )
    return ctx


def step(c):
    states = [NS(active=True, context=c)]
    scoring.before_control(states)
    scoring.after_control(states)
    return scoring.score(c.task, c)[0]


def target(c, name, *offset):
    pose = c.ep_spec.entity_poses[name]
    return np.array(pose[:3]) + quat_rotate_vec(np.array(pose[3:]), offset)


@pytest.mark.parametrize("delay,expected", [(45, True), (46, False)])
def test_drill_release_deadline(delay, expected):
    c = episode(1)
    assert not scoring.score(c.task, c)[0]
    assert not step(c)
    screw = c.scene["screw"].pose
    other = screw[0].clone()
    held = target(c, "screw", 0, 0, 0.108)
    c.servo.move(held)
    c.scene["drill"].pose[1, :3] = torch.tensor(held) + Scene.env_origins[1]
    c.scene["drill"].pose[1, 3:] = screw[1, 3:]
    for _ in range(95):
        if c.clutch_time_s is not None:
            break
        assert not step(c)
    assert c.clutch_time_s is not None
    assert c.unload_time_s is None
    assert torch.equal(screw[0], other)
    c._controls += delay - 1
    c.scene["drill"].pose[1, 2] += 0.060
    assert step(c) is expected
    assert c.events == ["ph2_bit_seated", "bosch_go_clutch_brake_click"]


@pytest.mark.parametrize("delay,expected", [(30, True), (31, False)])
def test_board_must_open_jaws_after_snap(delay, expected):
    c = episode(2)
    goal = target(c, "slot_board", 0, 0, 0.032)
    c.scene["ram"].pose[1, :3] = torch.tensor(goal) + Scene.env_origins[1]
    c.scene["ram"].pose[1, 3:] = c.scene["slot_board"].pose[1, 3:]
    c.servo.move(goal)
    c.pair_forces["ram_slot"] = 3.5
    assert not step(c)
    assert c.latch_clicked
    c._controls += delay - 1
    c.servo.move(goal, 0.035)
    assert step(c) is expected
    assert c.peak_insert_force_n == 3.5


def test_lunchbox_requires_both_wings_after_seal():
    c = episode(3)
    c.servo.move(target(c, "box_body", -0.08, 0, 0.06))
    assert not step(c)
    assert not c.front_snapped
    c.servo.move(target(c, "box_body", 0, 0, 0.075))
    for _ in range(25):
        step(c)
    assert c.seal_compressed
    c.servo.move(target(c, "box_body", -0.08, 0, 0.06))
    assert not step(c)
    c.servo.move(target(c, "box_body", 0, -0.07, 0.06))
    assert step(c)
    assert not step(episode(3))


def test_card_must_be_held_in_throat_and_released_at_tray():
    c = episode(4)
    left, right = c.servo.left, c.servo.right
    right.move(target(c, "stapler_base", 0, 0.006, 0.058))
    assert not step(c)
    assert not c.staple_clinched
    left.move(obj_pos(c, "card") + (0, 0.035, 0.011))
    step(c)
    left.move(target(c, "stapler_base", 0, 0.110, 0.033))
    assert not step(c)
    assert c.staple_clinched
    right.move(np.zeros(3))
    tray = (0.330, 0.225, 0.024)
    left.move(tray)
    for _ in range(8):
        assert not step(c)
    left.move(tray, 0.032)
    assert step(c)


def test_battery_buzzer_requires_seated_cell():
    c = episode(5)
    left, right = c.servo.left, c.servo.right
    button = target(c, "tester", 0, -0.074, 0.035)
    right.move(button)
    assert not step(c)
    assert not c.buzzer_heard
    left.move(target(c, "tester", 0, 0.088, 0.030))
    right.move(obj_pos(c, "battery"))
    step(c)
    right.move(target(c, "tester", 0, -0.017, 0.038))
    assert not step(c)
    assert c.spring_compressed
    right.move(target(c, "tester", 0, -0.0225, 0.034))
    assert not step(c)
    right.move(button)
    assert step(c)
    assert step(c)
    assert c.events.count("test_button_2p4khz_power_beep") == 1


def test_open_gripper_near_drill_cannot_advance_screw():
    c = episode(1)
    held = target(c, "screw", 0, 0, 0.108)
    c.servo.move(held, 0.038)
    c.scene["drill"].pose[1, :3] = torch.tensor(held) + Scene.env_origins[1]
    c.scene["drill"].pose[1, 3:] = c.scene["screw"].pose[1, 3:]
    c.phase = "push_drive_engage"
    assert not step(c)
    assert not c.events
    assert c.screw_s == c.ep_spec.params["s_init_m"]


def test_no_success_before_first_control():
    for index in range(1, 6):
        c = episode(index)
        assert not scoring.score(c.task, c)[0]
        assert not c.events


def test_board_matches_script_with_same_evidence():
    model = episode(2)
    script = episode(2)
    script.step_idx = 0
    script.time_s = 0.0
    script.scripted = True
    script.scene.env_origins = torch.zeros_like(Scene.env_origins)
    for prop in script.scene.values():
        prop.pose[1, :3] -= Scene.env_origins[1]
    goal = target(model, "slot_board", 0, 0, 0.032)
    for c in (model, script):
        origin = c.scene.env_origins[1]
        c.scene["ram"].pose[1, :3] = torch.tensor(goal) + origin
        c.scene["ram"].pose[1, 3:] = c.scene["slot_board"].pose[1, 3:]
        c.servo.move(goal)
        c.servo.positions[1] = torch.tensor(goal) + origin
        assert not step(c)
        c.servo.joints[1] = angle_for_width(0.035)
        c.time_s = c.dt
        assert step(c)
    assert script.events == model.events
    assert scoring.score(script.task, script) == scoring.score(
        model.task, model,
    )


@pytest.mark.parametrize("dx,dy,yaw", [
    (0, 0, 180), (0, 0, 90), (0, 0, 5), (0.01, 0, 0), (0, 0.01, 0),
])
def test_misaligned_board_cannot_snap(dx, dy, yaw):
    from scipy.spatial.transform import Rotation

    c = episode(2)
    goal = target(c, "slot_board", dx, dy, 0.032)
    board = Rotation.from_quat(c.scene["slot_board"].pose[1, 3:].numpy())
    ram = board * Rotation.from_euler("z", yaw, degrees=True)
    pose = c.scene["ram"].pose[1]
    pose[:3] = torch.tensor(goal) + Scene.env_origins[1]
    pose[3:] = torch.tensor(ram.as_quat())
    initial = pose.clone()
    c.servo.move(goal)
    assert not step(c)
    c.servo.move(goal, 0.035)
    assert not step(c)
    assert not c.latch_clicked
    assert not c.events
    assert torch.equal(pose, initial)
