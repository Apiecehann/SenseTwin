"""Acceptance and resource-summary regressions for Sonic Collide."""
import json
import sys
from types import SimpleNamespace

from scripts import benchmark_sonic_collide as benchmark
from sensetwin.learning.visualization import replay_audio
from tests.sensors.audio.test_replay_audio_reporting import _modal_metadata


def test_resource_summary_ignores_absent_gpu_samples():
    samples = [{"cpu_percent": 10.0}, {"cpu_percent": None},
               {"utilization_percent": 25.0}]
    assert benchmark._summary(samples, "cpu_percent") == {
        "mean": 10.0, "max": 10.0, "samples": 1}
    assert benchmark._summary(samples, "memory_used_mib") is None
    assert benchmark._summary(samples, "utilization_percent")["max"] == 25.0


def test_sampling_summary_records_requested_and_observed_intervals():
    summary = benchmark._sampling_summary(
        [{"elapsed_s": 0.0}, {"elapsed_s": 0.11}, {"elapsed_s": 0.23}], 0.1)
    assert summary["requested_interval_s"] == 0.1
    assert summary["sample_count"] == 3
    assert summary["observed_interval_s"] == 0.115
    assert summary["duration_s"] == 0.23


def test_acceptance_uses_encoded_levels_events_and_energy():
    energy = replay_audio._energy_audit(
        SimpleNamespace(friction_sources=(), n_samples=4800),
        _modal_metadata())
    result = {"wav": {"peak_dbfs": -12.0,
                      "gated": {"rms_dbfs": -30.0}},
              "events_summary": {"in_clip_count": 1, "first_time_s": 0.1,
                                 "last_time_s": 0.1, "total_energy_j": 0.01},
              "energy_audit": energy}
    accepted = benchmark._acceptance(result)
    assert accepted["passed"]
    assert accepted["policy"].endswith("not_calibration")
    result["wav"]["peak_dbfs"] = -40.0
    assert not benchmark._acceptance(result)["passed"]
    result["wav"]["peak_dbfs"] = -12.0
    result["energy_audit"]["balance_residual_j"] = 1.0
    assert not benchmark._acceptance(result)["checks"]["energy_balanced"]


def test_benchmark_v3_report_resources_and_silence_gate(tmp_path, monkeypatch):
    for name in ("audio_observation.npz", "automatic_contacts.npz"):
        (tmp_path / name).write_bytes(b"artifact")
    payload = {"ok": True, "peak_rss_bytes": 123456, "result": {
        "stages_s": {"render_s": 2.0}, "wav": {"peak_dbfs": None,
        "gated": {"rms_dbfs": None}},
        "events_summary": {"in_clip_count": 0}, "energy_audit": {}}}
    samples = [{"elapsed_s": 0.0, "cpu_percent": 50.0,
                "memory_rss_bytes": 1000, "gpu_available": False},
               {"elapsed_s": 0.1, "cpu_percent": 100.0,
                "memory_rss_bytes": 2000, "gpu_available": False}]
    monkeypatch.setattr(benchmark, "_execute_worker", lambda *args: (
        2.0, False, samples, payload))
    monkeypatch.setattr(benchmark, "_environment", lambda: {
        "logical_cpus": 4, "gpu_probe": None})
    args = SimpleNamespace(
        artifacts=tmp_path, out=tmp_path / "benchmark.json", render=True,
        wav_out=tmp_path / "rendered.wav", skip_friction_compile=False,
        sample_interval=0.1)
    report = benchmark.run_benchmark(args)
    assert report["schema"] == "sensetwin.sonic_collide_benchmark.v3"
    assert report["resources"]["sampling"]["sample_count"] == 2
    assert report["resources"]["cpu_process_percent"]["max"] == 100.0
    assert report["resources"]["cpu_capacity_percent"]["max"] == 25.0
    assert report["resources"]["peak_rss_bytes"] == 123456
    assert not report["resources"]["gpu_available"]
    assert report["resources"]["gpu_device"] is None
    assert not report["acceptance"]["passed"]
    json.dumps(report)


def test_gpu_probe_reports_device_and_total_memory(monkeypatch):
    monkeypatch.setattr(benchmark.shutil, "which", lambda name: "nvidia-smi")
    monkeypatch.setattr(benchmark.subprocess, "run", lambda *a, **k: (
        SimpleNamespace(stdout="25, 100, 8192, Test GPU\n")))
    probe = benchmark._gpu_sample()
    assert probe["gpu_available"]
    assert probe["name"] == "Test GPU"
    assert probe["memory_total_mib"] == 8192.0


def test_render_benchmark_exits_nonzero_when_acceptance_fails(
        tmp_path, monkeypatch):
    args = SimpleNamespace(out=tmp_path / "benchmark.json", render=True)
    monkeypatch.setattr(benchmark, "parse_args", lambda argv: args)
    monkeypatch.setattr(benchmark, "run_benchmark", lambda args: {
        "ok": True, "within_cap": True, "acceptance": {"passed": False}})
    assert benchmark.main([]) == 1
    assert args.out.is_file()


def test_measure_renderer_uses_replay_renderer_factory(monkeypatch):
    renderer = object()
    calls = []

    def factory(path):
        calls.append(path)
        return renderer

    monkeypatch.setattr(replay_audio, "_renderer", factory)
    monkeypatch.setattr(replay_audio, "_native_path", lambda path: "native")
    stages = {}
    assert benchmark._measure_renderer(True, False, None, stages) is renderer
    assert calls == ["native"]
    assert stages["renderer_init_s"] >= 0.0


def test_measure_renderer_skips_disabled_initialization(monkeypatch):
    def unexpected_factory(path):
        raise AssertionError("renderer factory should not be called")

    monkeypatch.setattr(replay_audio, "_renderer", unexpected_factory)
    stages = {}
    assert benchmark._measure_renderer(False, True, None, stages) is None
    assert stages == {}


def test_peak_rss_uses_psutil_without_platform_scaling(monkeypatch):
    process = SimpleNamespace(memory_info=lambda: SimpleNamespace(
        peak_wset=123456, rss=999))
    monkeypatch.setitem(sys.modules, "psutil", SimpleNamespace(
        Process=lambda: process))
    assert benchmark._peak_rss_bytes() == 123456


def test_peak_rss_returns_none_when_unavailable(monkeypatch):
    monkeypatch.setitem(sys.modules, "psutil", None)
    assert benchmark._peak_rss_bytes() is None


def test_worker_error_preserves_original_traceback_when_rss_fails(monkeypatch):
    def measure(*args):
        raise ValueError("original render failure")

    def peak_rss():
        raise RuntimeError("RSS measurement failure")

    monkeypatch.setattr(benchmark, "_measure", measure)
    monkeypatch.setattr(benchmark, "_peak_rss_bytes", peak_rss)
    payloads = []
    queue = SimpleNamespace(put=payloads.append)
    benchmark._worker("unused", True, True, "unused.wav", queue)
    assert len(payloads) == 1
    assert not payloads[0]["ok"]
    assert "ValueError: original render failure" in payloads[0]["error"]
    assert "RSS measurement failure" not in payloads[0]["error"]
    assert payloads[0]["peak_rss_bytes"] is None
