"""CLI worker and report data-contract regressions for the benchmark."""
from dataclasses import dataclass
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts import benchmark_sonic_collide as benchmark
from scripts.benchmark_sonic_collide_checks import acceptance, cache_checks


def test_cap_seconds_default_remains_backward_compatible():
    assert benchmark.parse_args([]).cap_seconds == 300.


def test_cap_seconds_accepts_custom_positive_value():
    assert benchmark.parse_args(["--cap-seconds", "1800"]).cap_seconds == 1800.


@pytest.mark.parametrize("value", ["0", "-1", "nan", "inf", "-inf"])
def test_cap_seconds_rejects_invalid_values(value, capsys):
    with pytest.raises(SystemExit) as error:
        benchmark.parse_args([f"--cap-seconds={value}"])

    assert error.value.code == 2
    assert "--cap-seconds must be finite and positive" in capsys.readouterr(
        ).err


@pytest.fixture
def worker_environment(monkeypatch, tmp_path):
    library = tmp_path / "pbr_principled.dll"
    # The worker writes this variable directly before starting its process.
    monkeypatch.setenv("PBR_NATIVE_LIB", "")
    monkeypatch.setattr(benchmark, "_single_thread_environment", lambda: None)
    monkeypatch.setattr(benchmark, "native_library_path", lambda _: library)


@pytest.mark.usefixtures("worker_environment")
@pytest.mark.parametrize("cap_seconds", [None, 1800.])
def test_execute_worker_passes_cap_to_lifecycle(
        monkeypatch, tmp_path, cap_seconds):
    captured = {}

    def process(**kwargs):
        captured.update(kwargs)
        return object()

    def lifecycle(*args):
        captured["lifecycle"] = args
        return 0., False, [], {"ok": True}

    context = SimpleNamespace(Queue=lambda: object(), Process=process)
    monkeypatch.setattr(benchmark.mp, "get_context", lambda _name: context)
    monkeypatch.setattr(benchmark, "_execute_worker_lifecycle", lifecycle)
    args = SimpleNamespace(render=True, sample_interval=.1,
                           verify_determinism=False)
    if cap_seconds is not None:
        args.cap_seconds = cap_seconds

    benchmark._execute_worker(args, tmp_path)

    expected = 300. if cap_seconds is None else cap_seconds
    assert captured["lifecycle"][3] == expected


@pytest.mark.usefixtures("worker_environment")
@pytest.mark.parametrize("long_report", [None, Path("long-report.json")])
def test_worker_preserves_optional_long_report(monkeypatch, tmp_path,
                                               long_report):
    captured = {}

    def process(**kwargs):
        captured.update(kwargs)
        return object()

    context = SimpleNamespace(Queue=lambda: object(), Process=process)
    monkeypatch.setattr(benchmark.mp, "get_context", lambda _name: context)
    monkeypatch.setattr(
        benchmark, "_execute_worker_lifecycle",
        lambda *_args: (0., False, [], {"ok": True}))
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


@pytest.mark.parametrize("use_reference,expected", [
    (False, None), (True, ["a", "b"])])
def test_render_report_keeps_complete_cache_checks(
        tmp_path, monkeypatch, use_reference, expected):
    from sensetwin.learning.visualization import replay_audio
    from sensetwin.sensors.audio import (
        automatic_contact_io, automatic_contact_stream,
    )

    manifest = _Manifest(
        sample_rate=48000., n_samples=48000, channel_count=2,
        window={"core_s": 1., "pre_roll_s": 0., "tail_s": 0.},
        telemetry_root=tmp_path / "telemetry",
        metrics={"working_set_bytes": 4096, "captured_work_j": .5,
                 "allowance_work_j": 1.})
    cache = cache_checks([
        {"kind": "cache", "entries": 2, "bytes": 128}])
    monkeypatch.setattr(automatic_contact_io, "open_automatic_contacts",
                        lambda _path: object())
    monkeypatch.setattr(replay_audio, "open_observation_artifact",
                        lambda _path: SimpleNamespace(scene=SimpleNamespace(
                            group_objects=[])))
    monkeypatch.setattr(automatic_contact_stream, "run_streaming_apply",
                        lambda *_args, **_kwargs: manifest)
    reference = tmp_path / "reference.json" if use_reference else None
    if reference is not None:
        reference.write_text(json.dumps({"resources": {
            "peak_rss_bytes": 1024 * 1024}, "result": {
                "metrics": {"working_set_bytes": 4096,
                            "warmup_complete": True},
                "wav": {"sha256": ["a", "b"]}}}), encoding="utf-8")
    rendered_metrics = {"cache_bytes": 128,
        "cache_total_limit_bytes": 64 * 1024 * 1024,
        "working_set_bytes": 4096, "warmup_complete": True}
    captured = {}

    def render(*_args):
        captured["repeat"] = _args[-1]
        repeat_hash = ["a", "b"] if _args[-1] else None
        return {"sha256": ["a", "b"], "channel_correlation": .5}, {}, (
            repeat_hash), {
            "metrics": rendered_metrics}

    monkeypatch.setattr(benchmark, "render_and_validate", render)
    monkeypatch.setattr(benchmark, "telemetry_audit", lambda *_args: (
        {}, cache))

    result = benchmark._measure_in_root(
        tmp_path, tmp_path / "artifacts", True, tmp_path / "rendered.wav",
        True, reference)

    assert result["cache_checks"] == cache
    assert result["cache_checks"]["observed"] is True
    assert result["cache_metrics"]["cache_bytes"] == 128
    assert result["metrics"]["allowance_utilization"]["ratio"] == .5
    assert result["bounded"]["cache_bytes"] == 128
    assert acceptance(result)["checks"]["cache_evidence"] is True
    assert captured["repeat"] is (not use_reference)
    assert result["reference_pcm_sha256"] == expected
