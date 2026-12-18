"""Check the ceramic sweep keeps its scene and uses one listening gain."""

import numpy as np
import pytest

from sensetwin.envs.sim2real_bench import all_tasks
from sensetwin.envs.sim2real_bench.benchmark_config import (
    benchmark_cfg,
    task_from_cfg,
)
from sensetwin.envs.sim2real_bench.run_hang_mug import _gain
from sensetwin.envs.sim2real_bench.tasks_3d import task_3d_02_hang_mug


def test_same_identifier_keeps_distinct_scenes():
    ceramic = task_3d_02_hang_mug(rolling_mm=0.025)
    registered = all_tasks()[ceramic.task_id]
    assert "PINYU" in registered.title_en
    assert ceramic.timed_waypoints
    for task in (ceramic, registered):
        cfg = benchmark_cfg(task, tactile_type="none", include_cameras=False)
        assert task_from_cfg(cfg) is task
        assert cfg.episode.length_s == task.duration_s


def test_shared_gain_uses_loudest_stem():
    first = dict(audio=np.array([0.1]), impact=np.array([-0.5]))
    second = dict(audio=np.array([0.2]), impact=np.array([-0.1]))
    gain = _gain([(first, {}), (second, {})])
    assert gain * 0.5 == pytest.approx(10 ** (-3 / 20))
