"""Check borrowed samples and mutable Bench peak snapshots."""

from unittest.mock import Mock

import torch

from sensetwin.envs.sim2real_bench.benchmark_sampling import _SamplingMixin


def test_batched_peaks_keep_independent_storage():
    env = _SamplingMixin()
    env.cfg = Mock(benchmark_batch_normal_forces=True)
    env.pair_monitors = {"hit": Mock()}
    env.pad_monitors = {}
    env._last_pair_forces = {"hit": torch.zeros(2)}
    env._last_pad_forces = {}
    sample = torch.tensor([[float("nan")], [float("inf")]])
    batch = Mock()
    batch.read_deferred.return_value = sample
    env._force_binding = Mock(path="batch")
    env._force_binding.select.return_value = batch

    env._read_contact_peaks()
    first = env._last_pair_forces["hit"]
    assert first.tolist() == [0, torch.finfo(torch.float32).max]
    assert sample.isnan()[0, 0] and sample.isinf()[1, 0]

    first[1] = 3
    sample.fill_(2)
    env._read_contact_peaks()
    second = env._last_pair_forces["hit"]
    env._clear_contact_peaks()
    assert first.tolist() == [0, 3]
    assert second.tolist() == [2, 3]
    assert sample.tolist() == [[2], [2]]
