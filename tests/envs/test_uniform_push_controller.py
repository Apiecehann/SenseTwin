"""Focused tests for the constant-speed Cartesian push controller."""

import math
from types import SimpleNamespace

import pytest
import torch

from sensetwin.envs.controllers import build_controller
from sensetwin.envs.controllers import uniform_push
from sensetwin.envs.controllers.uniform_push import (
    APPROACH_STEPS,
    CLOSE_STEPS,
    DESCEND_STEPS,
    UniformPushController,
)


class _Servo:
    def __init__(
        self,
        env,
        position,
        rotation,
        max_tool_step,
        *,
        hold_position=False,
        hold_rotation=False,
    ):
        self.position_value = position.clone()
        self.rotation_value = rotation.clone()
        self.max_tool_step = max_tool_step
        self.gain = 0.6
        self.lead_scale = 1.0
        self.gains = []
        self.lead_scales = []
        self.hold_position = hold_position
        self.hold_rotation = hold_rotation
        self.targets = []
        self.widths = []

    def position(self, env):
        return self.position_value

    def rotation(self, env):
        return self.rotation_value

    def act(self, env, target, rotation, width):
        self.gains.append(self.gain)
        self.lead_scales.append(self.lead_scale)
        self.targets.append(target.clone())
        self.widths.append(width)
        if not self.hold_position:
            self.position_value = target.clone()
        if not self.hold_rotation:
            self.rotation_value = rotation.clone()
        return torch.zeros((env.num_envs, 1), device=env.device)


class _Scene(dict):
    pass


def _environment(
    monkeypatch,
    *,
    hold_position=False,
    hold_rotation=False,
    initial_rotation=None,
):
    position = torch.tensor([[0.4, -0.1, 0.3]])
    rotation = (
        torch.eye(3).unsqueeze(0)
        if initial_rotation is None
        else initial_rotation.clone()
    )
    block = torch.tensor([[0.5, -0.14, 0.02]])

    def factory(env, max_tool_step):
        return _Servo(
            env,
            position,
            rotation,
            max_tool_step,
            hold_position=hold_position,
            hold_rotation=hold_rotation,
        )

    monkeypatch.setattr(uniform_push, "PoseServo", factory)
    scene = _Scene(specimen=SimpleNamespace(
        data=SimpleNamespace(root_link_pose_w=SimpleNamespace(torch=block))
    ))
    scene.env_origins = torch.zeros((1, 3))
    return SimpleNamespace(
        num_envs=1,
        device="cpu",
        cfg=SimpleNamespace(
            sim=SimpleNamespace(dt=1 / 600),
            decimation=20,
            gripper_open_q=0.04,
            gripper_closed_q=0.0,
        ),
        scene=scene,
    )


def _misaligned_rotation():
    target = torch.tensor(
        ((0.0, 1.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.0, -1.0))
    )
    cosine, sine = math.cos(0.1), math.sin(0.1)
    tilt = torch.tensor(
        ((1.0, 0.0, 0.0), (0.0, cosine, -sine), (0.0, sine, cosine))
    )
    return (target @ tilt).unsqueeze(0)


def _advance(controller, env, steps):
    for _ in range(steps):
        controller.act(env)


def _reach_phase(controller, env, phase):
    if phase != "approach":
        _advance(controller, env, APPROACH_STEPS)


def test_registry_builds_uniform_push():
    assert isinstance(build_controller("uniform_push"), UniformPushController)


def test_phase_timing_and_constant_push_speed(monkeypatch):
    env = _environment(monkeypatch)
    controller = UniformPushController()

    controller.act(env)
    expected = torch.tensor(
        ((0.0, 1.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.0, -1.0))
    ).unsqueeze(0)
    assert torch.equal(controller.rotation, expected)
    assert torch.equal(controller.servo.rotation_value, expected)

    _advance(controller, env, APPROACH_STEPS - 1)
    assert controller.phase == "descend"

    _advance(controller, env, DESCEND_STEPS)
    assert controller.phase == "close"

    close_position = controller.servo.position(env).clone()
    close_start = len(controller.servo.targets)
    _advance(controller, env, CLOSE_STEPS - 1)
    assert controller.phase == "close"
    assert torch.equal(controller.servo.position(env), close_position)
    controller.act(env)
    assert len(controller.servo.targets) - close_start == CLOSE_STEPS
    assert torch.equal(controller.servo.position(env), close_position)
    assert controller.phase == "push"
    assert controller.servo.gain == 0.6
    snapshot = controller.push_target.clone()

    controller.act(env)
    assert controller.servo.gain == 1.0
    first = controller.push_target.clone()
    step = uniform_push.PUSH_SPEED_M_S * (
        env.cfg.sim.dt * env.cfg.decimation
    )
    assert step == pytest.approx(0.08 / 30, abs=1e-7)
    assert controller.servo.max_tool_step == 0.003
    assert first[0, 1] - snapshot[0, 1] == pytest.approx(step, abs=1e-7)
    assert first[0, 0] == snapshot[0, 0]
    assert first[0, 2] == snapshot[0, 2]
    assert controller.servo.gains[-1] == 1.0

    _advance(controller, env, 9)
    assert controller.push_target[0, 1] - snapshot[0, 1] == pytest.approx(
       10 * step, abs=1e-7
    )
    assert all(gain == 1.0 for gain in controller.servo.gains[-10:])


def test_only_push_uses_full_position_gain(monkeypatch):
    env = _environment(monkeypatch)
    controller = UniformPushController()
    air_steps = APPROACH_STEPS + DESCEND_STEPS + CLOSE_STEPS

    _advance(controller, env, air_steps)
    assert controller.phase == "push"
    assert controller.servo.gains[:air_steps] == [0.6] * air_steps
    assert controller.servo.lead_scales[:air_steps] == [1.0] * air_steps
    controller.act(env)
    assert controller.servo.gains[air_steps:] == [1.0]
    start = uniform_push.PUSH_LEAD_START
    expected = start + (uniform_push.PUSH_LEAD_SCALE - start) / 10
    assert controller.servo.lead_scales[-1] == pytest.approx(expected)

    _advance(controller, env, 8)
    assert controller.servo.lead_scales[-1] == pytest.approx(
        start + (uniform_push.PUSH_LEAD_SCALE - start) * 0.9
    )
    controller.act(env)
    assert controller.servo.lead_scale == uniform_push.PUSH_LEAD_SCALE
    _advance(controller, env, 5)
    assert controller.servo.lead_scale == uniform_push.PUSH_LEAD_SCALE


def test_first_push_step_preserves_close_then_full_gain(monkeypatch):
    env = _environment(monkeypatch)
    controller = UniformPushController()
    air_steps = APPROACH_STEPS + DESCEND_STEPS + CLOSE_STEPS

    controller.act(env)
    _advance(controller, env, air_steps - 2)
    assert controller.phase == "close"
    controller.act(env)

    assert controller.phase == "push"
    assert controller.servo.gains[-1] == 0.6
    assert controller.servo.max_tool_step == 0.008
    controller.act(env)
    assert controller.servo.gains[-1] == 1.0
    assert controller.servo.max_tool_step == 0.003


def test_phase_order_and_gripper_commands(monkeypatch):
    env = _environment(monkeypatch)
    controller = UniformPushController()
    phases = []
    for _ in range(60 + 40 + CLOSE_STEPS + 1):
        phases.append(controller.phase)
        controller.act(env)

    assert phases == (
        ["approach"] * 60
        + ["descend"] * 40
        + ["close"] * CLOSE_STEPS
        + ["push"]
    )
    air_steps = 60 + 40
    assert controller.servo.widths[:air_steps] == (
        [env.cfg.gripper_open_q] * air_steps
    )
    assert controller.servo.widths[air_steps:] == (
        [env.cfg.gripper_closed_q] * (CLOSE_STEPS + 1)
    )
    close_targets = controller.servo.targets[
        air_steps:air_steps + CLOSE_STEPS
    ]
    assert all(torch.equal(target, controller.pre) for target in close_targets)


@pytest.mark.parametrize("phase", ["approach", "descend"])
def test_orientation_gate_blocks_phase_advance(monkeypatch, phase):
    initial = _misaligned_rotation() if phase == "approach" else None
    env = _environment(
        monkeypatch,
        hold_rotation=phase == "approach",
        initial_rotation=initial,
    )
    controller = UniformPushController()
    if phase == "descend":
        _reach_phase(controller, env, phase)
        controller.servo.hold_rotation = True
        controller.servo.rotation_value = _misaligned_rotation()

    _advance(controller, env, APPROACH_STEPS + DESCEND_STEPS)

    assert controller.phase == phase


@pytest.mark.parametrize("phase", ["approach", "descend"])
def test_position_gate_blocks_phase_advance(monkeypatch, phase):
    env = _environment(monkeypatch, hold_position=phase == "approach")
    controller = UniformPushController()
    if phase == "descend":
        _reach_phase(controller, env, phase)
        assert controller.phase == "descend"
        controller.servo.hold_position = True

    _advance(controller, env, APPROACH_STEPS + DESCEND_STEPS)

    assert controller.phase == phase
