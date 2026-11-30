"""Native CUDA solves must work without a user-supplied library search path."""

from __future__ import annotations

import subprocess
import sys

import pytest
import torch

from deps.torch_runtime import solve_linear_system


def test_cpu_solution_and_singular_failure_are_preserved():
    matrix = torch.tensor([[3., 1.], [1., 2.]])
    rhs = torch.tensor([9., 8.])
    torch.testing.assert_close(solve_linear_system(matrix, rhs), torch.tensor([2., 3.]))
    with pytest.raises(torch.linalg.LinAlgError):
        solve_linear_system(torch.zeros((2, 2)), rhs)


def test_unrelated_runtime_error_is_not_retried(monkeypatch):
    calls = []

    def fail(*args):
        calls.append(args)
        raise RuntimeError("unrelated backend failure")

    monkeypatch.setattr(torch.linalg, "solve", fail)
    with pytest.raises(RuntimeError, match="unrelated backend failure"):
        solve_linear_system(torch.eye(2), torch.ones(2))
    assert len(calls) == 1


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU is required")
def test_cuda_kinematics_solves_in_a_fresh_process():
    # A subprocess prevents another test's loaded shared libraries from masking the
    # first-call failure. Include the null-space term to exercise both solves.
    code = """
import torch
from hardware.kinematics import solve_position_step
current = torch.zeros((1, 3), device="cuda")
target = torch.tensor([[0.05, -0.02, 0.03]], device="cuda")
jacobian = torch.cat([torch.eye(3, device="cuda"), torch.zeros((3, 4), device="cuda")], dim=1).unsqueeze(0)
for _ in range(2):
    result = solve_position_step(current, jacobian, target,
        q_current=torch.zeros((1, 7), device="cuda"),
        q_rest=torch.ones((1, 7), device="cuda"), posture_gain=0.1,
        damping=1e-6, gain=1.0, max_joint_step=1.0)
    assert result.is_cuda
    torch.testing.assert_close((jacobian @ result.unsqueeze(-1)).squeeze(-1), target)
    torch.testing.assert_close(result[:, 3:], torch.full((1, 4), 0.1, device="cuda"))
"""
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stdout + result.stderr
