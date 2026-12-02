"""Regression tests for the shared trial seed policy."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace


ROOT = Path(__file__).resolve().parents[2]


def _load(name: str, relative: str):
    path = ROOT / relative
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def test_trial_seed_does_not_depend_on_wave_width() -> None:
    trials = _load("_trial_policy", "sensetwin/runtime/trials.py")
    wide = trials.TrialPlan(100, trials=8)
    narrow = trials.TrialPlan(100, trials=8)

    wide_seeds = [trial.seed for trial in wide.wave(8)]
    narrow_seeds = [
        trial.seed
        for width in (3, 3, 2)
        for trial in narrow.wave(width)
    ]

    assert wide_seeds == list(range(100, 108))
    assert narrow_seeds == wide_seeds


def test_reset_trial_uses_plan_seed(monkeypatch) -> None:
    calls = SimpleNamespace(seeds=[], resets=[])
    monkeypatch.setitem(
        sys.modules,
        "torch",
        SimpleNamespace(manual_seed=calls.seeds.append),
    )
    module = _load(
        "_trial_reset",
        "sensetwin/runtime/trial_reset.py",
    )

    class Env:
        def reset(self, *, seed: int, env_ids: list[int]) -> None:
            calls.resets.append((seed, env_ids))

    class Exporter:
        def __init__(self) -> None:
            self.discarded: list[int] = []

        def discard(self, env_id: int) -> None:
            self.discarded.append(env_id)

    exporter = Exporter()
    seed = module.reset_trial(
        Env(),
        env_id=3,
        trial=2,
        seed_of=lambda trial: 100 + trial,
        exporter=exporter,
    )

    assert seed == 102
    assert calls.seeds == [102]
    assert calls.resets == [(102, [3])]
    assert exporter.discarded == [3]


def test_entry_points_use_trial_plan_not_wave_offsets() -> None:
    collect_setup = (ROOT / "scripts/collect_setup.py").read_text(
        encoding="utf-8"
    )
    collect_loop = (ROOT / "scripts/collect_loop.py").read_text(
        encoding="utf-8"
    )
    evaluate = (ROOT / "scripts" / "eval_rollout.py").read_text(
        encoding="utf-8"
    )

    for source in (collect_setup, collect_loop, evaluate):
        assert "wave_seed" not in source
    assert "TrialPlan(" in collect_setup
    assert "reset_trials(" in collect_loop
    assert "TrialPlan(" in evaluate
    assert "reset_trials(" in evaluate
