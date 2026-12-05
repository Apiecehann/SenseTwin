"""The task collector refuses a Bench task and names the Bench collector.

A Bench task has its own collector: `scripts/bench.py collect` builds the
environment through `benchmark_cfg`, runs the task's scripted controller and
writes the same policy-dataset schema with Bench success and variant semantics.
The task collector cannot supply either the episode attempts or the episode
success predicate, so it must not build a Bench scene and fail much later in
recording.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

import scripts.collect_setup as collect_setup
from sensetwin.envs.sim2real_bench.benchmark_config import BenchmarkEnvCfg


def test_collect_refuses_a_bench_task(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "sensetwin.envs.registry.load_cfg",
        lambda task_id: BenchmarkEnvCfg,
    )

    with pytest.raises(ValueError) as error:
        collect_setup._configure_task(
            SimpleNamespace(),
            "tac_03_paper_cup_lift",
            1,
        )

    message = str(error.value)
    assert "scripts/bench.py collect tac_03_paper_cup_lift" in message
