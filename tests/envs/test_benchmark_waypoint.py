"""Waypoint progress fails closed, and servo targets contain no gravity bias."""

from __future__ import annotations

from types import SimpleNamespace

import torch

from sensetwin.envs.sim2real_bench import servos
from sensetwin.envs.sim2real_bench.task_kit import (
    BimanualWaypoint,
    BimanualWaypointController,
    FrankaWaypoint,
    FrankaWaypointController,
)
from sensetwin.robots.kinematics import ToolPoint


class _Servo:
    def __init__(self, position: tuple[float, float, float]) -> None:
        self.position = position
        self.commands = 0

    def command(self, *_args, **_kwargs) -> None:
        self.commands += 1

    def tool_pos(self) -> torch.Tensor:
        return torch.tensor([self.position])

    def ori_err_rad(self, *_args, **_kwargs) -> float:
        return 0.0


class _Robot:
    def __init__(self) -> None:
        self.joint_names = [
            *(f"fr3_joint{i}" for i in range(1, 8)),
            "left_driver_joint",
            "left_spring_link_joint",
            "left_coupler_joint",
            "left_follower_joint",
        ]
        self.body_names = ["base", "left_pad", "right_pad"]
        self.target = None
        pose = torch.zeros((1, 3, 7))
        pose[:, :, 3] = 1.0
        self.data = SimpleNamespace(
            joint_pos=SimpleNamespace(torch=torch.zeros((1, 11))),
            default_joint_pos=SimpleNamespace(torch=torch.zeros((1, 7))),
            body_link_pose_w=SimpleNamespace(torch=pose),
            body_link_jacobian_w=SimpleNamespace(
                torch=torch.zeros((1, 2, 6, 7))
            ),
            joint_stiffness=SimpleNamespace(
                torch=torch.full((1, 7), 400.0)
            ),
            joint_damping=SimpleNamespace(
                torch=torch.full((1, 7), 80.0)
            ),
            joint_pos_limits=SimpleNamespace(
                torch=torch.stack(
                    (
                        torch.full((1, 7), -20.0),
                        torch.full((1, 7), 20.0),
                    ),
                    dim=-1,
                )
            ),
        )

    def set_joint_position_target(self, target: torch.Tensor) -> None:
        self.target = target


def _waypoint(name: str, *, reached: bool, steps: int) -> FrankaWaypoint:
    target = (0.0, 0.0, 0.0) if reached else (1.0, 0.0, 0.0)
    return FrankaWaypoint(
        name=name,
        pos=lambda _ctx: torch.tensor(target),
        rot=None,
        width=0.0,
        tol=0.01,
        max_steps=steps,
    )


def test_an_unreached_waypoint_fails_instead_of_advancing() -> None:
    exited: list[str] = []
    first = _waypoint("first", reached=False, steps=2)
    first.on_exit = lambda _ctx: exited.append("first")
    controller = FrankaWaypointController(
        [
            first,
            _waypoint("second", reached=True, steps=1),
        ]
    )
    ctx = SimpleNamespace(
        servo=_Servo((0.0, 0.0, 0.0)),
        phase="",
        device="cpu",
    )

    controller.step(ctx)
    controller.step(ctx)

    assert controller.failed is True
    assert controller.idx == 0
    assert "first" in controller.failure
    assert exited == []


def test_a_reached_waypoint_still_advances() -> None:
    controller = FrankaWaypointController(
        [
            _waypoint("first", reached=True, steps=1),
            _waypoint("second", reached=True, steps=1),
        ]
    )
    ctx = SimpleNamespace(
        servo=_Servo((0.0, 0.0, 0.0)),
        phase="",
        device="cpu",
    )

    controller.step(ctx)

    assert controller.failed is False
    assert controller.idx == 1
    assert controller.history == ["first"]


def test_latched_press_releases_before_its_waypoint_deadline() -> None:
    press = _waypoint("press", reached=False, steps=58)
    press.dwell = 16
    press.finish_on = lambda ctx: ctx.latch_clicked
    release = _waypoint("release", reached=True, steps=20)
    controller = FrankaWaypointController([press, release])
    ctx = SimpleNamespace(
        servo=_Servo((0.0, 0.0, 0.0)),
        device="cpu",
        task=SimpleNamespace(timed_waypoints=True),
        latch_clicked=False,
    )

    controller.step(ctx)
    assert controller.idx == 0
    ctx.latch_clicked = True
    controller.step(ctx)
    controller.step(ctx)

    assert ctx.phase == "release"
    assert controller.history == ["press", "release"]
    assert not controller.failed


def test_bimanual_unreached_waypoint_fails_closed() -> None:
    waypoint = BimanualWaypoint(
        name="unreached",
        left_pos=lambda _ctx: torch.tensor([1.0, 0.0, 0.0]),
        left_rot=None,
        left_grip=0.0,
        right_pos=lambda _ctx: torch.tensor([1.0, 0.0, 0.0]),
        right_rot=None,
        right_grip=0.0,
        tol=0.01,
        max_steps=2,
    )
    controller = BimanualWaypointController([waypoint])
    ctx = SimpleNamespace(
        servo=SimpleNamespace(
            left=_Servo((0.0, 0.0, 0.0)),
            right=_Servo((0.0, 0.0, 0.0)),
        ),
        phase="",
        device="cpu",
    )

    controller.step(ctx)
    controller.step(ctx)

    assert controller.failed is True
    assert controller.idx == 0
    assert "unreached" in controller.failure


def test_servo_adds_no_gravity_bias_to_the_joint_target(
    monkeypatch,
) -> None:
    robot = _Robot()
    monkeypatch.setattr(
        servos,
        "finger_tool_point",
        lambda *_args, **_kwargs: ToolPoint(
            name="midpoint",
            body_ids=(1, 2),
            jacobian_rows=(0, 1),
        ),
    )
    monkeypatch.setattr(
        servos,
        "solve_position_step",
        lambda *_args, **_kwargs: torch.ones((1, 7)),
    )
    servo = servos.FrankaRobotiqServo(robot, dt=1.0 / 30.0)

    servo.command(
        torch.zeros((1, 3)),
        torch.eye(3),
        half_width=0.04,
    )

    assert robot.target is not None
    assert torch.allclose(
        robot.target[0, servo.arm_ids],
        torch.full((7,), 6.0),
    )
