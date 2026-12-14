"""Focused tests for the constant-speed Cartesian push controller."""

from types import SimpleNamespace

import pytest
import torch

from sensetwin.envs.controllers import build_controller
from sensetwin.envs.controllers import uniform_push
from sensetwin.envs.controllers.uniform_push import UniformPushController


class _Servo:
    def __init__(self, env, position, rotation, max_tool_step):
        self.position_value = position.clone()
        self.rotation_value = rotation.clone()
        self.max_tool_step = max_tool_step
        self.targets = []

    def position(self, env):
        return self.position_value

    def rotation(self, env):
        return self.rotation_value

    def act(self, env, target, rotation, width):
        self.targets.append(target.clone())
        self.position_value = target.clone()
        return torch.zeros((env.num_envs, 1), device=env.device)


class _Scene(dict):
    pass


def _environment(monkeypatch):
    position = torch.tensor([[0.4, -0.1, 0.3]])
    rotation = torch.eye(3).unsqueeze(0)
    block = torch.tensor([[0.5, -0.14, 0.02]])

    def factory(env, max_tool_step):
        return _Servo(env, position, rotation, max_tool_step)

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
            gripper_closed_q=0.0,
        ),
        scene=scene,
    )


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

    for _ in range(59):
        controller.act(env)
    assert controller.phase == "descend"

    for _ in range(40):
        controller.act(env)
    assert controller.phase == "push"
    assert controller.servo.max_tool_step == 0.003
    snapshot = controller.push_target.clone()

    controller.act(env)
    first = controller.push_target.clone()
    assert first[0, 1] - snapshot[0, 1] == pytest.approx(0.0005, abs=1e-7)
    assert first[0, 0] == snapshot[0, 0]
    assert first[0, 2] == snapshot[0, 2]

    for _ in range(9):
        controller.act(env)
    assert controller.push_target[0, 1] - snapshot[0, 1] == pytest.approx(
        0.005, abs=1e-7
    )
