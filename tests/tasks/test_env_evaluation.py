"""The task env's evaluation aggregation: reading the success latch off the device.

These do not build a simulator. The bug they pin was a *type* bug rather than a physics one: the warp-first environment
is not uniformly warp-typed, so the two buffers this reads arrive in different flavours — the task-owned
``first_success_step_wp`` is a ``wp.array``, while the manager's own ``reset_terminated`` is a **torch** tensor on the
device. Calling ``.numpy()`` on the second is what the original code did, and on CUDA it raises rather than returning;
nothing tested it, so nothing noticed.
"""

from __future__ import annotations

import pytest
import torch

from tasks.env import TaskEnv

pytest.importorskip("warp")
import warp as wp  # noqa: E402


class _Stub:
    """The minimum an ``evaluate_rollout`` call touches; it uses the real helper, not a copy of it."""

    _host_values = staticmethod(TaskEnv._host_values)

    def __init__(self, first_success_step, terminated=None):
        self.first_success_step_wp = first_success_step
        if terminated is not None:
            self.reset_terminated = terminated


def test_host_values_reads_warp_arrays_and_torch_tensors_alike():
    assert TaskEnv._host_values(wp.array([1, -1, 7], dtype=wp.int32)) == [1, -1, 7]
    assert TaskEnv._host_values(torch.tensor([1, -1, 7], dtype=torch.int32)) == [1, -1, 7]
    assert TaskEnv._host_values([True, False]) == [True, False]
    assert TaskEnv._host_values(None) is None


def test_host_values_does_not_coerce_a_step_counter_to_a_boolean():
    """Regression: ``-1`` means "never succeeded", and ``bool(-1)`` is ``True``.

    An earlier revision of this helper converted every value to ``bool`` on the way out, which turned every episode
    into a reported success — including the ones that never latched. The buffer holds *step indices*, not flags.
    """
    assert TaskEnv._host_values(wp.array([-1], dtype=wp.int32)) == [-1]
    assert bool(TaskEnv._host_values(wp.array([-1], dtype=wp.int32))[0]) is True, "bool(-1) is True, hence the guard"


def test_evaluate_rollout_reports_an_unlatched_episode_as_a_timeout():
    result = TaskEnv.evaluate_rollout(_Stub(wp.array([-1], dtype=wp.int32), torch.tensor([False])))
    assert result.per_env_success == (False,)
    assert result.first_success_step == (-1,)
    assert result.outcomes == ("timeout",)


def test_evaluate_rollout_reads_a_success_and_a_drop():
    latched = _Stub(wp.array([5], dtype=wp.int32), torch.tensor([False]))
    result = TaskEnv.evaluate_rollout(latched)
    assert result.per_env_success == (True,)
    assert result.first_success_step == (5,)
    assert result.outcomes == ("success",)

    # Never latched, but a termination fired: the label distinguishes "the cup left the workspace" from a timeout.
    dropped = _Stub(wp.array([-1], dtype=wp.int32), torch.tensor([True]))
    assert TaskEnv.evaluate_rollout(dropped).outcomes == ("dropped",)


def test_evaluate_rollout_accepts_a_cuda_tensor_where_the_bug_was():
    """The failing case: a device tensor has no usable ``.numpy()``."""
    if not torch.cuda.is_available():
        pytest.skip("no CUDA device")
    result = TaskEnv.evaluate_rollout(
        _Stub(wp.array([-1], dtype=wp.int32), torch.tensor([False], device="cuda:0"))
    )
    assert result.outcomes == ("timeout",)
