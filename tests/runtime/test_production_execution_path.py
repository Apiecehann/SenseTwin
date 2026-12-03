"""Production entry points use the shared execution engine."""

from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


def test_production_modes_use_wave_execution() -> None:
    paths = (
        ROOT / "scripts" / "collect_wave.py",
        ROOT / "scripts" / "eval_rollout.py",
        ROOT / "sensetwin" / "runtime" / "runner" / "run_task_wave.py",
        ROOT / "sensetwin" / "runtime" / "wave_runtime.py",
    )
    for path in paths:
        source = path.read_text(encoding="utf-8")
        assert "WaveExecution(" in source, path


def test_production_modes_only_step_through_engine() -> None:
    paths = (
        ROOT / "scripts" / "collect.py",
        ROOT / "scripts" / "collect_wave.py",
        ROOT / "scripts" / "eval.py",
        ROOT / "scripts" / "eval_rollout.py",
        ROOT / "sensetwin" / "runtime" / "wave_runtime.py",
    )
    for path in paths:
        source = path.read_text(encoding="utf-8")
        assert ".step(" not in source, path
