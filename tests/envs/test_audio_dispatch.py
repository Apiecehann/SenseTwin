"""Each audio task opts into its own evidence, even with shared IDs."""

from types import SimpleNamespace as NS
from unittest.mock import patch

import pytest

from sensetwin.envs.sim2real_bench import (
    benchmark_scoring,
    score_aud,
    score_counting,
    score_pouring,
    score_tuning,
    sim26_tasks_audio,
    tasks_audio,
)


@pytest.mark.parametrize(
    "task", tasks_audio.get_tasks(), ids=lambda t: t.task_id,
)
def test_legacy_audio_keeps_task_predicate(task):
    ctx = NS(task=task, scene={"legacy": object()}, scripted=False)
    benchmark_scoring.prepare(ctx)
    assert type(ctx._tracker) is benchmark_scoring.Tracker
    assert not hasattr(ctx, "phase_start_s")
    with patch.object(task, "check_success") as check:
        assert benchmark_scoring.score(task, ctx) is check.return_value
        check.assert_called_once_with(ctx)


@pytest.mark.parametrize("factory, expected", [
    (sim26_tasks_audio.pouring, score_pouring.Pouring),
    (sim26_tasks_audio.pill_counting, score_counting.Counting),
    (sim26_tasks_audio.shake_sort, score_aud.Sorting),
    (sim26_tasks_audio.spatula_scrape, score_aud.Scrape),
    (sim26_tasks_audio.tuning, score_tuning.Tuning),
])
def test_sim26_audio_preserves_tracker_with_microphone(factory, expected):
    task = factory()
    _assert_tracker(task, expected)
    _assert_tracker(sim26_tasks_audio._with_microphone(task), expected)


def _assert_tracker(task, expected):
    ctx = NS(task=task, scene={"microphone": object()}, scripted=False,
             ep_spec=NS(params={}))
    with patch.object(expected, "__init__", return_value=None):
        benchmark_scoring.prepare(ctx)
    assert type(ctx._tracker) is expected
    ctx = NS(task=task, scene={"microphone": object()}, scripted=True)
    benchmark_scoring.prepare(ctx)
    assert type(ctx._tracker) is benchmark_scoring.Tracker
