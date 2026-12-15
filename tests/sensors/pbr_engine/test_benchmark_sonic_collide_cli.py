"""CLI worker and report data-contract regressions for the benchmark."""
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts import benchmark_sonic_collide as benchmark
from scripts.benchmark_sonic_collide_checks import acceptance, cache_checks


@pytest.mark.parametrize("long_report", [None, Path("long-report.json")])
def test_worker_preserves_optional_long_report(monkeypatch, tmp_path,
                                               long_report):
    captured = {}

    def process(**kwargs):
        captured.update(kwargs)
        return object()

    context = SimpleNamespace(Queue=lambda: object(), Process=process)
    monkeypatch.setattr(benchmark, "_single_thread_environment", lambda: None)
    monkeypatch.setattr(benchmark, "native_library_path", lambda _root: (
        tmp_path / "pbr_principled.dll"))
    monkeypatch.setattr(benchmark.mp, "get_context", lambda _name: context)
    monkeypatch.setattr(benchmark, "_execute_worker_lifecycle", lambda *_args: (
        0., False, [], {"ok": True}))
    args = SimpleNamespace(render=True, sample_interval=.1,
                           verify_determinism=False)

    benchmark._execute_worker(args, tmp_path, long_report=long_report)

    expected = None if long_report is None else str(long_report)
    assert captured["args"][4] == expected


@dataclass
class _Manifest:
    sample_rate: float
    n_samples: int
    channel_count: int
    window: dict
    telemetry_root: Path
    metrics: dict


def test_render_report_keeps_complete_cache_checks(tmp_path, monkeypatch):
    from sensetwin.learning.visualization import replay_audio
    from sensetwin.sensors.audio import (
        automatic_contact_io, automatic_contact_stream,
    )

    manifest = _Manifest(
        sample_rate=48000., n_samples=48000, channel_count=2,
        window={"core_s": 1., "pre_roll_s": 0., "tail_s": 0.},
        telemetry_root=tmp_path / "telemetry",
        metrics={"working_set_bytes": 4096})
    cache = cache_checks([
        {"kind": "cache", "entries": 2, "bytes": 128}])
    monkeypatch.setattr(automatic_contact_io, "open_automatic_contacts",
                        lambda _path: object())
    monkeypatch.setattr(replay_audio, "open_observation_artifact",
                        lambda _path: SimpleNamespace(scene=SimpleNamespace(
                            group_objects=[])))
    monkeypatch.setattr(automatic_contact_stream, "run_streaming_apply",
                        lambda *_args, **_kwargs: manifest)
    monkeypatch.setattr(benchmark, "render_and_validate", lambda *_args: (
        {}, {}, None, {"metrics": {}}))
    monkeypatch.setattr(benchmark, "telemetry_audit", lambda *_args: (
        {}, cache))

    result = benchmark._measure_in_root(
        tmp_path, tmp_path / "artifacts", True, tmp_path / "rendered.wav",
        False, None)

    assert result["cache_checks"] == cache
    assert result["cache_checks"]["observed"] is True
    assert acceptance(result)["checks"]["cache_evidence"] is True
