"""Bench report selection across both collection paths and replay."""

import json
from types import SimpleNamespace

import pytest

from scripts import bench
from sensetwin.envs.sim2real_bench import audio_binding, collector, harness
from tests.envs.test_benchmark_audio_archive import _batches


@pytest.mark.parametrize("mode", ["collect", "run"])
def test_bench_option(monkeypatch, mode):
    task = SimpleNamespace()
    monkeypatch.setattr(bench, "_load_manip_tasks", lambda: {"test": task})

    def run(selected, **kw):
        assert selected.rigid_work == "trace"
        assert kw["seed"] == 0
        return dict(success=True)

    def collect(selected, **kw):
        assert selected.rigid_work == "trace"
        assert kw["base_seed"] == 0
        return dict(saved_episodes=10)

    monkeypatch.setattr(harness, "run_benchmark_task", run)
    monkeypatch.setattr(collector, "collect_benchmark_dataset", collect)
    args = [mode, "test", "--rigid-work", "trace", "--seed", "0"]
    assert bench.main(args) == 0
    assert not hasattr(task, "rigid_work")


def test_report_does_not_require_archive(tmp_path, monkeypatch):
    cursor, batches = _batches(tmp_path, monkeypatch)
    for batch in batches:
        cursor.bind(batch)
    evidence = SimpleNamespace(cursor=cursor)
    preview = SimpleNamespace(evidence=evidence, archive=None)
    path = tmp_path / "rigid_work.json"
    audio_binding.write_report(SimpleNamespace(_preview_audio=preview), path)
    assert json.loads(path.read_text()) == cursor.diagnostic()
