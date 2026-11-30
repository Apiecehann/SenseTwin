"""The hold-pose measurement: finding where a spring-servo arm actually comes to rest.

These use a synthetic ringing plant rather than a simulator, because the property being tested is a property of the
*loop*: when may a sequence of poses be called settled? The plant underneath only supplies the sequence.

The regression worth keeping is the window. An under-damped servo passes through zero velocity twice per swing, so
"the pose stopped changing since the last step" declares victory at every turning point — on the real arm that is
0.055 rad, 24 mm at the tool, from where it ends up.
"""

from __future__ import annotations

import math

import torch

from hardware.robots.hold import HOLD_SETTLE_STEPS, HOLD_TOLERANCE, HOLD_WINDOW_STEPS, settle_pose

TARGET = 0.25


class _Plant:
    """A pose sequence with a step-counted `advance`, so tests can assert on when the loop stopped."""

    def __init__(self, poses: list[float]):
        self.poses = poses
        self.index = 0
        self.advances = 0

    def sample(self) -> torch.Tensor:
        return torch.tensor([self.poses[min(self.index, len(self.poses) - 1)]])

    def advance(self) -> None:
        self.index += 1
        self.advances += 1


def _ringing(amplitude: float, period: int, steps: int, until: int) -> list[float]:
    """A pose that swings about :data:`TARGET` for *until* steps and then holds still."""
    poses = []
    for step in range(steps):
        if step < until:
            poses.append(TARGET + amplitude * math.cos(2.0 * math.pi * step / period))
        else:
            poses.append(TARGET)
    return poses


def test_the_budget_is_longer_than_the_window_it_measures_over():
    """A budget shorter than one window can never accept anything; the two constants must not be inverted."""
    assert HOLD_WINDOW_STEPS < HOLD_SETTLE_STEPS
    assert 0.0 < HOLD_TOLERANCE


def test_a_plant_that_is_already_still_settles_after_one_window():
    plant = _Plant([TARGET] * 10)
    pose, steps, deviation = settle_pose(plant.sample, plant.advance, window=4, max_steps=50)
    assert float(pose[0]) == TARGET
    assert steps == 3, "a window of four samples needs three advances"
    assert deviation == 0.0


def test_a_ringing_plant_is_not_called_settled_at_a_turning_point():
    """The regression: a zero-velocity step is not an arrival.

    With a period of seven steps the pose is back where it started every seven steps and passes through the target
    twice per swing, so a one-step test would stop almost immediately with the arm still swinging by the full
    amplitude. The window rejects those, and the loop only returns once the ringing has actually stopped.
    """
    plant = _Plant(_ringing(amplitude=0.5, period=7, steps=60, until=20))
    pose, steps, deviation = settle_pose(plant.sample, plant.advance, window=7, max_steps=60)
    assert float(pose[0]) == TARGET
    assert steps >= 20, f"stopped at step {steps}, while the plant was still ringing until step 20"
    assert deviation <= HOLD_TOLERANCE


def test_a_plant_that_never_settles_returns_the_budget_and_its_residual():
    """The budget is what binds on the real arm, so it must cap the loop and say how far from settled it was."""
    plant = _Plant(_ringing(amplitude=0.5, period=7, steps=100, until=100))
    pose, steps, deviation = settle_pose(plant.sample, plant.advance, window=7, max_steps=12)
    assert steps == 12, "the budget must cap the loop rather than run until the plant settles"
    assert deviation > HOLD_TOLERANCE, "an unsettled pose must report a residual, not a false zero"
    assert plant.advances == 12


def test_a_budget_too_short_to_fill_a_window_reports_no_measurement():
    plant = _Plant([TARGET, TARGET])
    pose, steps, deviation = settle_pose(plant.sample, plant.advance, window=5, max_steps=2)
    assert steps == 2
    assert deviation == float("inf"), "nothing was measured over a full window, so the deviation is not zero"
    assert float(pose[0]) == TARGET


def test_the_returned_pose_is_a_copy():
    """It is returned from a live joint buffer, so a view would keep changing after the loop reported a pose."""
    live = torch.tensor([TARGET])
    pose, _, _ = settle_pose(lambda: live, lambda: None, window=2, max_steps=5)
    live[0] = -1.0
    assert float(pose[0]) == TARGET
