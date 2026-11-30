"""Relative weld transforms preserve the measured assembly pose (docs/02-tasks §14)."""

import math
import torch
from deps.newton_welds import relative_pose
from hardware.kinematics import quat_to_matrix


def test_relative_weld_pose_round_trip_with_rotated_table():
    a = torch.tensor([[0.4, 0.1, 0.05, 0.0, 0.0, math.sqrt(0.5), math.sqrt(0.5)]])
    b = torch.tensor([[0.15, 0.35, 0.06, math.sqrt(0.5), 0.0, 0.0, math.sqrt(0.5)]])
    result = relative_pose(a, b)
    assert torch.allclose(result[:, :3], torch.tensor([[0.25, 0.25, 0.01]]), atol=1e-6)
    assert torch.allclose(
        quat_to_matrix(a[:, 3:]) @ quat_to_matrix(result[:, 3:]),
        quat_to_matrix(b[:, 3:]),
        atol=1e-6,
    )
