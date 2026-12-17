"""Small-duration contracts for bounded repeated-artifact apply evidence."""
from dataclasses import dataclass
import json
from pathlib import Path
from types import SimpleNamespace
import tracemalloc

import pytest

from scripts import benchmark_sonic_collide as benchmark
from scripts import benchmark_sonic_collide_reporting as reporting
from scripts import benchmark_sonic_collide_repeat as repeating
from scripts.benchmark_sonic_collide_render import (
    bounded_evidence, pcm_reference,
)
from scripts.benchmark_sonic_collide_repeat import (
    RepeatingContacts, repeat_artifact_readers,
)


@dataclass(frozen=True)
class _Batch:
    sample_index: int
    capture_sequence: int
    time_s: float
    duration_s: float
    pair_impact_runs: tuple = ()
    member_motion: object = None


class _Contacts:
    path = Path("contacts.npz")
    cfg = object()
    manifest = {"first_capture_sequence": 0,
                "last_capture_sequence": 1000}

    def iter_batches(self):
        for index in range(7):
            yield _Batch(index, index * 200, index / 30., 1 / 30.)


class _Observation:
    path = Path("observation.npz")
    scene = object()
    sample_rate = 48000.
    n_samples = 9600
    channel_count = 2
    core_s = .1
    pre_roll_s = 0.
    tail_s = 0.

    def close(self):
        pass

    def iter_windows(self):
        for start in range(0, self.n_samples, 4800):
            yield _ObservationWindow(
                start_sample=start, stop_sample=start + 4800,
                pre_roll_start_sample=start, tail_stop_sample=start + 4800,
                sample_rate=self.sample_rate,
                observation=_ObservationPayload(4800, .1))


@dataclass(frozen=True)
class _ObservationWindow:
    start_sample: int
    stop_sample: int
    pre_roll_start_sample: int
    tail_stop_sample: int
    sample_rate: float
    observation: object


@dataclass(frozen=True)
class _ObservationPayload:
    n_samples: int
    duration_s: float


def test_repeated_contact_clocks_and_final_window_are_absolute():
    contacts, observation, metadata = repeat_artifact_readers(
        _Contacts(), _Observation(), .4)
    batches = list(contacts.iter_batches())

    assert metadata == {
        "requested_duration_s": .4, "source_duration_s": .2,
        "cycle_duration_s": .2, "repeat_count": 2, "sample_count": 19200,
        "contact_period_samples": 6}
    assert len(batches) == 13
    assert batches[6] == _Batch(6, 1200, .2, 1 / 30.)
    assert batches[7] == _Batch(7, 1201, .2 + 1 / 30., 1 / 30.)
    assert batches[-1].sample_index == 12
    assert batches[-1].time_s == pytest.approx(12 / 30.)
    windows = list(contacts.iter_windows())
    assert [window.start_sample for window in windows] == [0, 3, 6, 9]
    assert windows[-1].stop_sample == 12
    assert observation.n_samples == 19200


def test_repeated_observation_bounds_do_not_shift_local_payloads(monkeypatch):
    monkeypatch.setattr(repeating, "open_observation_artifact",
                        lambda *_args, **_kwargs: _Observation())
    _, observation, _ = repeat_artifact_readers(
        _Contacts(), _Observation(), .4)
    windows = list(observation.iter_windows())

    assert [window.start_sample for window in windows] == [
        0, 4800, 9600, 14400]
    assert [window.stop_sample for window in windows] == [
        4800, 9600, 14400, 19200]
    assert windows[-1].observation.n_samples == 4800
    assert windows[-1].observation.duration_s == .1


def test_repeated_batch_reader_retention_is_independent_of_duration():
    source = _Contacts()
    contacts = RepeatingContacts(
        source, 20., source_duration_s=.2, core_s=.1,
        pre_roll_s=0., tail_s=0.)
    tracemalloc.start()
    try:
        for _ in range(100):
            next(contacts.iter_batches())
        baseline = tracemalloc.get_traced_memory()[0]
        for _ in contacts.iter_batches():
            assert tracemalloc.get_traced_memory()[0] <= baseline + 65536
    finally:
        tracemalloc.stop()


def test_bounded_cli_requires_apply_only_and_accepts_configurable_cap():
    args = benchmark.parse_args([
        "--bounded-apply-seconds", "180", "--cap-seconds", "1800"])
    assert args.bounded_apply_seconds == 180.
    assert args.cap_seconds == 1800.
    with pytest.raises(SystemExit):
        benchmark.parse_args([
            "--bounded-apply-seconds", "180", "--render"])
    with pytest.raises(SystemExit):
        benchmark.parse_args(["--bounded-apply-seconds", "0"])


def test_bounded_render_cli_requires_render_and_excludes_apply_mode():
    args = benchmark.parse_args([
        "--render", "--bounded-render-seconds", "18"])
    assert args.bounded_render_seconds == 18.
    for values in (["--bounded-render-seconds", "18"],
                   ["--render", "--bounded-render-seconds", "0"],
                   ["--render", "--bounded-render-seconds", "18",
                    "--bounded-apply-seconds", "180"]):
        with pytest.raises(SystemExit):
            benchmark.parse_args(values)


def test_apply_report_schema_contains_resource_and_acceptance_evidence(
        tmp_path, monkeypatch):
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    for name in ("audio_observation.npz", "automatic_contacts.npz"):
        (artifacts / name).write_bytes(b"artifact")
    monkeypatch.setattr(reporting, "environment", lambda: {
        "logical_cpus": 1, "gpu_probe": None})
    args = SimpleNamespace(
        render=False, wav_out=tmp_path / "unused.wav", sample_interval=.1,
        bounded_apply_seconds=.4, cap_seconds=10.)
    manifest = {"sample_rate": 48000., "n_samples": 19200,
                "event_count": 2, "friction_chunk_count": 3}
    metrics = {"sample_count": 19200, "working_set_bytes": 4096,
               "warmup_complete": True, "record_count": 5,
               "window_count": 4}
    payload = {"ok": True, "peak_rss_bytes": 8192, "result": {
        "stages_s": {"streaming_apply_s": 1.}, "apply_manifest": manifest,
        "metrics": metrics, "bounded_apply": {
            "requested_duration_s": .4, "repeat_count": 2,
            "cycle_duration_s": .2, "sample_count": 19200}}}

    report = reporting.build_report(
        args, artifacts, 1., False, [], payload)

    assert report["ok"] is True
    assert report["schema"] == "sensetwin.sonic_collide_benchmark.v6"
    assert report["render"] is False
    assert report["wav_out"] is None
    assert report["cap_s"] == 10.
    assert report["within_cap"] is True
    assert report["resources"]["peak_rss_bytes"] == 8192
    assert report["resources"]["working_set_bytes"] == 4096
    assert report["resources"]["warmup_complete"] is True
    assert report["acceptance"]["passed"] is True
    assert report["result"]["metrics"]["sample_count"] == 19200


def test_apply_metrics_capture_peak_and_working_set_at_apply_boundary(
        monkeypatch):
    monkeypatch.setattr(reporting, "working_set_bytes", lambda: 4096)
    monkeypatch.setattr(reporting, "peak_rss_bytes", lambda: 8192)
    manifest = SimpleNamespace(n_samples=19200, metrics={"window_count": 4},
                               event_count=2, friction_chunk_count=3)
    metrics = reporting.apply_metrics(manifest)
    assert metrics["apply_peak_rss_bytes"] == 8192
    assert metrics["apply_working_set_bytes"] == 4096
    assert metrics["working_set_bytes"] == 4096


def test_apply_acceptance_rejects_clock_or_record_mismatch():
    result = {"apply_manifest": {
        "sample_rate": 48000., "n_samples": 19200,
        "event_count": 2, "friction_chunk_count": 3}, "metrics": {
            "sample_count": 19200, "record_count": 5,
            "warmup_complete": True}, "bounded_apply": {
                "requested_duration_s": .4, "repeat_count": 2,
                "cycle_duration_s": .2, "sample_count": 19200}}
    assert reporting.apply_acceptance(result)["passed"]
    result["metrics"]["sample_count"] += 1
    assert not reporting.apply_acceptance(result)["passed"]
    result["metrics"]["sample_count"] -= 1
    result["metrics"]["record_count"] += 1
    assert not reporting.apply_acceptance(result)["passed"]


@pytest.mark.parametrize("cap_seconds, timed_out", [
    (None, False), (None, True), (1800., False), (1800., True)])
def test_report_cap_matches_lifecycle_outcome(
        tmp_path, monkeypatch, cap_seconds, timed_out):
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    for name in ("audio_observation.npz", "automatic_contacts.npz"):
        (artifacts / name).write_bytes(b"artifact")
    monkeypatch.setattr(reporting, "environment", lambda: {
        "logical_cpus": 1, "gpu_probe": None})
    args = SimpleNamespace(
        render=False, wav_out=tmp_path / "unused.wav", sample_interval=.1)
    if cap_seconds is not None:
        args.cap_seconds = cap_seconds

    report = reporting.build_report(
        args, artifacts, 1., timed_out, [], {"ok": False})

    expected = 300. if cap_seconds is None else cap_seconds
    assert report["cap_s"] == expected
    assert report["timed_out"] is timed_out
    assert report["within_cap"] is (not timed_out)


def test_no_wav_long_report_preserves_repeat_and_bounded_comparison(
        tmp_path):
    path = tmp_path / "bounded.json"
    path.write_text(json.dumps({
        "resources": {"peak_rss_bytes": 8192, "warmup_complete": True},
        "result": {"metrics": {"working_set_bytes": 4096,
                               "warmup_complete": True}}}), encoding="utf-8")

    assert pcm_reference(path) is None
    evidence = bounded_evidence(
        {"peak_rss_bytes": 8192}, path,
        {"working_set_bytes": 4096, "warmup_complete": True}, 0)
    assert evidence["passed"] is True


def test_small_bounded_apply_uses_repeating_readers(tmp_path, monkeypatch):
    from sensetwin.learning.visualization import replay_audio
    from sensetwin.sensors.audio import (
        automatic_contact_io, automatic_contact_stream,
    )
    from sensetwin.sensors.audio.automatic_contact_stream_apply import (
        ApplyManifest,
    )

    contacts, observation, metadata = repeat_artifact_readers(
        _Contacts(), _Observation(), .4)
    monkeypatch.setattr(automatic_contact_io, "open_automatic_contacts",
                        lambda _path: _Contacts())
    monkeypatch.setattr(replay_audio, "open_observation_artifact",
                        lambda _path: _Observation())
    received = {}

    def apply(contact_reader, _root, *, observation_reader, **_kwargs):
        received.update(contacts=contact_reader, observation=observation_reader)
        return ApplyManifest(
            path="apply.jsonl", observation_path="observation.npz",
            contacts_path="contacts.npz", telemetry_root="telemetry",
            input_hash="input", policy_hash="policy", code_hash="code",
            sample_rate=48000., n_samples=observation_reader.n_samples,
            channel_count=2,
            window={"core_s": .1, "pre_roll_s": 0., "tail_s": 0.},
            event_count=2, friction_chunk_count=3,
            metrics={"window_count": 4})

    monkeypatch.setattr(automatic_contact_stream, "run_streaming_apply", apply)
    result = benchmark._measure_in_root(
        tmp_path, tmp_path / "artifacts", False, tmp_path / "unused.wav",
        False, None, .4)

    assert isinstance(received["contacts"], RepeatingContacts)
    assert received["observation"].n_samples == 19200
    assert result["bounded_apply"] == metadata
    assert result["metrics"]["sample_count"] == 19200
    assert reporting.apply_acceptance(result)["passed"]
