"""Ramp tracking through the position IK command path."""

import pytest
import torch

from sensetwin.robots.kinematics import solve_position_step


@pytest.mark.parametrize(
    ("gain", "expected_speed"),
    ((0.6, 0.054), (1.0, 0.08)),
)
def test_ik_command_tracks_push_ramp_without_overshoot(gain, expected_speed):
    control_dt = 1.0 / 30.0
    target_step = 0.08 * control_dt
    current = torch.zeros((1, 1))
    target = torch.zeros((1, 1))
    jacobian = torch.ones((1, 1, 1))
    speeds = []
    for _ in range(40):
        previous = current.item()
        target += target_step
        dq = solve_position_step(
            current,
            jacobian,
            target,
            damping=0.0,
            gain=gain,
            max_tool_step=0.003,
        )
        current = current + dq
        speeds.append((current.item() - previous) / control_dt)

    assert speeds[0] == pytest.approx(0.08 * gain, abs=1e-6)
    steady = speeds[1:]
    assert min(steady) >= expected_speed - 1e-6
    assert max(steady) <= expected_speed + 1e-6
    assert max(steady) - min(steady) < 1e-6
