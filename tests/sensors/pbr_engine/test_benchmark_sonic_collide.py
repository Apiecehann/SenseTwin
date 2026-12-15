"""Acceptance and resource-summary regressions for Sonic Collide."""
import json
import sys
from types import SimpleNamespace
from queue import Empty

from scripts import benchmark_sonic_collide as benchmark
from scripts import benchmark_sonic_collide_worker as worker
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


class _FakeClock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


class _FakeProcess:
    def __init__(self, clock, exit_at=float("inf")):
        self.clock, self.exit_at = clock, exit_at
        self.joins = []
        self.terminated = False

    @property
    def exitcode(self):
        return None if self.is_alive() else 0

    start = lambda self: None

    def is_alive(self):
        return self.clock.now < self.exit_at

    def join(self, timeout):
        self.joins.append(timeout)
        if self.exit_at <= self.clock.now + timeout:
            self.clock.now = self.exit_at

    def terminate(self):
        self.terminated = True
        self.exit_at = self.clock.now

    def kill(self):
        self.exit_at = self.clock.now


class _FakeQueue:
    def __init__(self, clock, payload=None, available_at=None):
        self.clock, self.payload = clock, payload
        self.available_at = available_at
        self.timeouts = []

    def get(self, timeout):
        self.timeouts.append(timeout)
        ready_at = self.clock.now + timeout
        if self.available_at is not None and self.available_at <= ready_at:
            self.clock.now = max(self.clock.now, self.available_at)
            return self.payload
        self.clock.now = ready_at
        raise Empty


def _worker_harness(monkeypatch, clock, process, queue):
    events, samples = [], [{"elapsed_s": 0.0}]
    sampler = SimpleNamespace(
        start=lambda: events.append("start"),
        stop_sampling=lambda: events.append("stop") or samples)
    context = SimpleNamespace(Queue=lambda: queue, Process=lambda **kw: process)
    monkeypatch.setattr(benchmark, "CAP_SECONDS", 20.0)
    monkeypatch.setattr(benchmark, "time", SimpleNamespace(perf_counter=clock))
    monkeypatch.setattr(benchmark.mp, "get_context", lambda method: context)
    monkeypatch.setattr(benchmark, "_Sampler", lambda *args: sampler)
    args = SimpleNamespace(
        skip_friction_compile=False, render=True,
        wav_out="rendered.wav", sample_interval=0.1)
    return args, events, samples


def test_worker_payload_precedes_cap_despite_lingering_process(monkeypatch):
    clock = _FakeClock()
    process = _FakeProcess(clock)
    payload = {"ok": True, "result": {"stages_s": {}}}
    queue = _FakeQueue(clock, payload, available_at=2.0)
    args, events, samples = _worker_harness(monkeypatch, clock, process, queue)

    elapsed, timed_out, observed, received = benchmark._execute_worker(
        args, "artifacts")

    assert elapsed == 2.0
    assert not timed_out
    assert received is payload
    assert observed is samples
    assert events == ["start", "stop"]
    assert process.terminated
    assert process.joins == [worker.EXIT_GRACE_SECONDS] * 2


def test_worker_without_payload_by_cap_times_out(monkeypatch):
    clock = _FakeClock()
    process = _FakeProcess(clock)
    queue = _FakeQueue(clock)
    args, events, _ = _worker_harness(monkeypatch, clock, process, queue)

    elapsed, timed_out, _, payload = benchmark._execute_worker(
        args, "artifacts")

    assert elapsed == benchmark.CAP_SECONDS
    assert timed_out
    assert not payload["ok"]
    assert "timed out" in payload["error"]
    assert events == ["start", "stop"]
    assert process.terminated
    assert all(0.0 < timeout <= worker.QUEUE_POLL_SECONDS
               for timeout in queue.timeouts)


def test_worker_early_exit_without_payload_fails(monkeypatch):
    clock = _FakeClock()
    process = _FakeProcess(clock, exit_at=0.5)
    queue = _FakeQueue(clock)
    args, events, _ = _worker_harness(monkeypatch, clock, process, queue)

    elapsed, timed_out, _, payload = benchmark._execute_worker(
        args, "artifacts")

    assert elapsed == 0.5
    assert not timed_out
    assert not payload["ok"]
    assert "exited without returning a result" in payload["error"]
    assert "exit code 0" in payload["error"]
    assert events == ["start", "stop"]
    assert not process.terminated


def test_worker_payload_exactly_at_cap_is_received(monkeypatch):
    clock = _FakeClock()
    process = _FakeProcess(clock)
    payload = {"ok": True, "result": {"stages_s": {}}}
    queue = _FakeQueue(clock, payload, available_at=20.0)
    args, events, _ = _worker_harness(monkeypatch, clock, process, queue)

    elapsed, timed_out, _, received = benchmark._execute_worker(
        args, "artifacts")

    assert elapsed == benchmark.CAP_SECONDS
    assert not timed_out
    assert received is payload
    assert events == ["start", "stop"]
    assert process.terminated
