"""Shared run artefacts and numerical primitives."""

from __future__ import annotations

import math

import torch

from sensetwin.math.rotation import quat_to_matrix
from sensetwin.robots.kinematics import quat_to_matrix as legacy_quat_to_matrix
from sensetwin.runs import RunInfo
from sensetwin.runtime.runlog import RunInfo as legacy_run_info


def test_quaternion_helper_preserves_tensor_contract() -> None:
    angle = math.pi / 2
    quat = torch.tensor(
        [[0.0, 0.0, math.sin(angle / 2), math.cos(angle / 2)]],
        dtype=torch.float32,
        requires_grad=True,
    )

    rotation = quat_to_matrix(quat)
    expected = torch.tensor(
        [[[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]],
        dtype=torch.float32,
    )

    assert torch.allclose(rotation, expected, atol=1e-6)
    assert rotation.dtype == quat.dtype
    assert rotation.device == quat.device
    assert rotation.requires_grad
    assert legacy_quat_to_matrix is quat_to_matrix


def test_runlog_paths_forward_to_runs() -> None:
    assert legacy_run_info is RunInfo
