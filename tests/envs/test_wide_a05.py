"""Check that wider detuning preserves the seeded Bench task."""

import numpy as np

from sensetwin.envs.sim2real_bench.aud05_tuning import tuning

from tests.envs.wide_a05 import wide_task


def sample(task):
    return task.sample_episode(np.random.default_rng(34), 0, 34)


def test_wide_case():
    normal = sample(tuning())
    task = wide_task()
    case = sample(task)
    assert case.params["initial_cents"] == 28
    assert abs(normal.params["initial_cents"]) <= 23
    case.params["initial_cents"] = normal.params["initial_cents"]
    assert case == normal
    assert round(case.params['target_hz'], 2) == 388.29
    assert sample(tuning()) == normal
