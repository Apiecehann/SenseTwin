"""The kinematics layer's damped-least-squares step: the bounds it obeys, the line it walks, and how it fails.

The Jacobians here are seeded random draws and identity blocks rather than a simulator's, which is what makes a claim
about the step a claim about the arithmetic: an undamped step removes the error, a limit bounds the tool's motion or a
joint, a far target is walked in a clipped straight line, the posture term pulls without disturbing the task, and a
batch does not share one environment's solution. The last two cases are the step's failures rather than its results — a
singular solve has to name the state it is in and not the rank. The row mapping, the tool point, the servo lead and the
orientation and axis-alignment tasks are `test_kinematics.py`'s.
"""

from __future__ import annotations

import pytest
import torch

from hardware.kinematics import solve_position_step

DTYPE = torch.float32


# ---------------------------------------------------------------------------- DLS step


def _random_jacobian(num_envs: int = 1, num_joints: int = 7, seed: int = 0) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return torch.randn((num_envs, 3, num_joints), generator=generator, dtype=DTYPE)


def test_one_undamped_step_removes_the_error_on_a_full_rank_jacobian():
    current = torch.zeros((1, 3), dtype=DTYPE)
    target = torch.tensor([[0.1, -0.2, 0.05]], dtype=DTYPE)
    jacobian = _random_jacobian()
    dq = solve_position_step(
        current, jacobian, target, damping=1e-6, gain=1.0, max_joint_step=100.0, clip_error=100.0
    )
    residual = target - current - (jacobian @ dq.unsqueeze(-1)).squeeze(-1)
    assert float(residual.norm()) < 1e-3


def test_the_step_moves_towards_the_target_not_away():
    current = torch.zeros((4, 3), dtype=DTYPE)
    target = torch.full((4, 3), 0.3, dtype=DTYPE)
    jacobian = _random_jacobian(num_envs=4, seed=3)
    dq = solve_position_step(current, jacobian, target, damping=1e-6, gain=1.0, max_joint_step=100.0, clip_error=100.0)
    delta = (jacobian @ dq.unsqueeze(-1)).squeeze(-1)
    assert torch.all(delta.norm(dim=-1) > 0)
    assert float((target - delta).norm(dim=-1).max()) < float(target.norm(dim=-1).max())


def test_tool_step_limit_bounds_the_commanded_tool_motion():
    current = torch.zeros((1, 3), dtype=DTYPE)
    target = torch.tensor([[5.0, 5.0, 5.0]], dtype=DTYPE)
    jacobian = _random_jacobian()
    dq = solve_position_step(
        current,
        jacobian,
        target,
        damping=1e-6,
        gain=1.0,
        max_joint_step=100.0,
        max_tool_step=0.01,
        clip_error=100.0,
    )
    delta = (jacobian @ dq.unsqueeze(-1)).squeeze(-1)
    assert float(delta.norm()) <= 0.01 + 1e-5


def test_joint_step_limit_bounds_every_joint():
    current = torch.zeros((1, 3), dtype=DTYPE)
    target = torch.tensor([[5.0, 5.0, 5.0]], dtype=DTYPE)
    jacobian = _random_jacobian()
    dq = solve_position_step(current, jacobian, target, damping=1e-6, gain=1.0, max_joint_step=0.03, clip_error=100.0)
    assert float(dq.abs().max()) <= 0.03 + 1e-6


def test_a_far_target_is_approached_in_a_clipped_straight_line():
    current = torch.zeros((1, 3), dtype=DTYPE)
    target = torch.tensor([[10.0, 0.0, 0.0]], dtype=DTYPE)
    jacobian = torch.eye(3, dtype=DTYPE).unsqueeze(0).repeat(1, 1, 1)
    jacobian = torch.cat([jacobian, torch.zeros((1, 3, 4), dtype=DTYPE)], dim=2)
    dq = solve_position_step(
        current, jacobian, target, damping=1e-6, gain=1.0, max_joint_step=100.0, clip_error=0.25
    )
    delta = (jacobian @ dq.unsqueeze(-1)).squeeze(-1)
    assert float(delta.norm()) == pytest.approx(0.25, abs=1e-4)


def test_the_posture_term_does_not_disturb_the_task():
    """The null-space pull must leave the tool's motion exactly as the task asked for it."""
    current = torch.zeros((1, 3), dtype=DTYPE)
    target = torch.tensor([[0.05, 0.02, -0.03]], dtype=DTYPE)
    jacobian = _random_jacobian(seed=11)
    q_current = torch.zeros((1, 7), dtype=DTYPE)
    q_rest = torch.ones((1, 7), dtype=DTYPE)

    task_only = solve_position_step(
        current, jacobian, target, damping=1e-6, gain=1.0, max_joint_step=100.0, clip_error=100.0
    )
    with_posture = solve_position_step(
        current,
        jacobian,
        target,
        q_current=q_current,
        q_rest=q_rest,
        posture_gain=0.5,
        damping=1e-6,
        gain=1.0,
        max_joint_step=100.0,
        clip_error=100.0,
    )
    assert not torch.allclose(task_only, with_posture), "the posture term should change the joint step"

    task_delta = (jacobian @ task_only.unsqueeze(-1)).squeeze(-1)
    posture_delta = (jacobian @ with_posture.unsqueeze(-1)).squeeze(-1)
    torch.testing.assert_close(task_delta, posture_delta, atol=1e-4, rtol=1e-4)


def test_the_posture_term_pulls_towards_the_rest_pose_without_a_task():
    """With a zero error the only motion left is the null-space pull, and it points at the rest pose."""
    current = torch.zeros((1, 3), dtype=DTYPE)
    q_current = torch.zeros((1, 7), dtype=DTYPE)
    q_rest = torch.ones((1, 7), dtype=DTYPE)
    dq = solve_position_step(
        current,
        _random_jacobian(seed=5),
        current.clone(),
        q_current=q_current,
        q_rest=q_rest,
        posture_gain=1.0,
        damping=1e-6,
        gain=1.0,
        max_joint_step=100.0,
        clip_error=100.0,
    )
    assert float(dq.norm()) > 0
    moved = q_current + dq
    assert float((q_rest - moved).norm()) < float((q_rest - q_current).norm()), "should have moved towards the rest pose"


def test_batched_environments_do_not_share_a_solution():
    current = torch.zeros((3, 3), dtype=DTYPE)
    targets = torch.tensor([[0.1, 0.0, 0.0], [0.0, -0.1, 0.0], [0.0, 0.0, 0.1]], dtype=DTYPE)
    jacobian = _random_jacobian(num_envs=3, seed=7)
    dq = solve_position_step(current, jacobian, targets, damping=1e-6, gain=1.0, max_joint_step=100.0, clip_error=100.0)
    deltas = (jacobian @ dq.unsqueeze(-1)).squeeze(-1)
    assert not torch.allclose(deltas[0], deltas[1])
    assert not torch.allclose(deltas[1], deltas[2])


def test_a_singular_damped_solve_names_the_state_and_not_the_rank():
    """A damped system is positive definite for any finite Jacobian, so a non-finite one is the state and not the rank.

    ``torch.linalg.solve`` calls what it finds "the input matrix is singular", which reads as "the arm's pose is
    unreachable" — the wrong thing to go looking for — and it is not even consistent about a ``nan`` input: CPU returns
    ``nan`` and CUDA raises. Measured on the tactile cycle, where this is the only place it fires: 143 control steps of
    a finite, quiet hold, and then every joint, the tool point and the Jacobian are ``nan`` at once, because a 25 mm
    object has been squeezed out of the two 40 mm gels and the contact that follows diverges (``docs/04-hardware``
    §14.4).
    """
    current = torch.zeros((1, 3), dtype=DTYPE)
    target = torch.tensor([[0.1, 0.0, 0.0]], dtype=DTYPE)
    with pytest.raises(torch._C._LinAlgError) as raised:
        solve_position_step(
            current,
            torch.full((1, 3, 7), float("nan"), dtype=DTYPE),
            target,
            damping=0.08,
            gain=1.0,
            max_joint_step=100.0,
            clip_error=100.0,
        )
    message = str(raised.value)
    assert "the arm's own state is not finite" in message, message
    assert "not finite" in message, message


def test_a_rank_deficient_jacobian_at_zero_damping_says_so():
    """The other failure this solve can have, and it is about the matrix: no damping and a Jacobian that drops a row."""
    current = torch.zeros((1, 3), dtype=DTYPE)
    target = torch.tensor([[0.1, 0.0, 0.0]], dtype=DTYPE)
    # Every column equal: the tool can only move along one direction, so J Jᵀ is singular.
    column = torch.tensor([[1.0], [0.0], [0.0]], dtype=DTYPE)
    jacobian = column.expand(1, 3, 7).clone()
    with pytest.raises(torch._C._LinAlgError) as raised:
        solve_position_step(
            current,
            jacobian,
            target,
            damping=0.0,
            gain=1.0,
            max_joint_step=100.0,
            clip_error=100.0,
        )
    message = str(raised.value)
    assert "positive definite for a positive damping" in message, message
    assert "0.0" in message, message
