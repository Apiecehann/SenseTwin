"""A scripted rotation can be a full matrix of waypoint coordinates."""

from types import SimpleNamespace

import numpy as np
import torch

from sensetwin.envs.sim2real_bench.task_kit import _eval_rot, _eval_vec


def test_waypoint_shape():
    ctx = SimpleNamespace(device="cpu")
    rotation = np.eye(3)
    assert torch.equal(_eval_rot(rotation, ctx), torch.eye(3))
    assert torch.equal(_eval_rot(lambda c: rotation, ctx), torch.eye(3))
    assert torch.equal(_eval_vec(iter([1, 2, 3]), ctx), torch.arange(1, 4))
