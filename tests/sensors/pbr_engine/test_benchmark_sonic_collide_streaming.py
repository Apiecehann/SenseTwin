"""Static and streaming memory invariants for the Sonic Collide benchmark."""
import ast
import json
import hashlib
from dataclasses import asdict
from pathlib import Path
import tracemalloc
import wave

import numpy as np
import pytest

from scripts import benchmark_sonic_collide as benchmark
from scripts import benchmark_sonic_collide_render as benchmark_render
from scripts.benchmark_sonic_collide_metrics import PCMMetrics, measure_wav
from scripts.benchmark_sonic_collide_render import bounded_evidence
from scripts.benchmark_sonic_collide_sampling import MAX_SAMPLES, Sampler
from sensetwin.sensors.audio.automatic_contact_stream_apply import ApplyManifest


def _repeat_manifest(telemetry_root):
    return ApplyManifest(
        path="apply.jsonl", observation_path="observation.npz",
        contacts_path="contacts.npz", telemetry_root=str(telemetry_root),
        input_hash="input", policy_hash="policy", code_hash="code",
        sample_rate=48., n_samples=480, channel_count=2,
        window={"core_s": .01, "pre_roll_s": 0., "tail_s": 0.},
        event_count=1, friction_chunk_count=2, metrics={"event_count": 1})


def _benchmark_sources():
    root = Path(benchmark.__file__).parent
    return sorted(root.glob("benchmark_sonic_collide*.py"))


def test_benchmark_never_materializes_history_or_full_array_oracles():
    forbidden = {"load_automatic_contacts", "_energy_audit", "_event_metrics",
                 "_wav_metrics", "render_spatial_48k", "readframes(-1)"}
    for path in _benchmark_sources():
        _assert_no_forbidden_calls(path, forbidden)
        _assert_no_history_text(path)


def _assert_no_forbidden_calls(path, forbidden):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        name = getattr(node.func, "attr", getattr(node.func, "id", ""))
        assert name not in forbidden, (path.name, name)


def _assert_no_history_text(path):
    text = path.read_text(encoding="utf-8")
    assert "History" not in text
    assert "for event in" not in text


def test_benchmark_files_and_functions_respect_size_limits():
    for path in _benchmark_sources():
        _assert_source_limits(path)


def _assert_source_limits(path):
    assert len(path.read_text(encoding="utf-8").splitlines()) < 300
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            length = node.end_lineno - node.lineno + 1
            assert length < 80, (path, node.name)


def test_encoded_wav_metrics_are_streamed_and_block_invariant(tmp_path):
    pcm = np.zeros((4800, 2), dtype="<i2")
    pcm[:2400, 0] = 12000
    pcm[2400:, 1] = -6000
    path = tmp_path / "audio.wav"
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(2)
        wav.setsampwidth(2)
        wav.setframerate(48000)
        wav.writeframes(pcm.tobytes())
    first = measure_wav(path, .1)
    second = measure_wav(path, .1)
    assert first == second
    assert first["samples"] == 4800
    assert first["sha256"][0] != first["sha256"][1]
    expected = [hashlib.sha256(pcm[:, channel].tobytes()).hexdigest()
                for channel in range(2)]
    assert first["sha256"] == expected
    assert first["per_channel"][0]["peak"] == pytest.approx(12000 / 32768)
    assert first["per_channel"][1]["peak"] == pytest.approx(6000 / 32768)


def test_encoded_wav_requires_pcm16_at_48khz(tmp_path):
    path = tmp_path / "wrong-rate.wav"
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(2)
        wav.setsampwidth(2)
        wav.setframerate(44100)
        wav.writeframes(np.zeros((1200, 2), dtype="<i2").tobytes())
    with pytest.raises(ValueError, match="48 kHz"):
        measure_wav(path, 1200 / 48000)


def test_repeat_render_isolates_telemetry_without_mutating_manifest(
        tmp_path, monkeypatch):
    from sensetwin.sensors.audio.pbr_engine.render import session

    telemetry_root = tmp_path / "telemetry"
    first_render = telemetry_root / "render" / "first.bin"
    first_render.parent.mkdir(parents=True)
    first_render.write_bytes(b"first render")
    manifest = _repeat_manifest(telemetry_root)
    original = asdict(manifest)
    repeat_root = tmp_path / "repeat-render"
    received = []

    def render(repeat_manifest, _output, *, renderer):
        received.append(repeat_manifest)
        record = repeat_root / "render" / "repeat.bin"
        record.parent.mkdir(parents=True)
        record.write_bytes(b"repeat render")

    monkeypatch.setattr(session, "run_streaming_render", render)
    monkeypatch.setattr(benchmark_render, "streaming_renderer",
                        lambda _root: object())
    monkeypatch.setattr(benchmark_render, "measure_wav",
                        lambda *_args: {"sha256": ["left", "right"]})

    benchmark_render._repeat_render(
        tmp_path, manifest, {"n_samples": 480, "sample_rate": 48},
        tmp_path / "rendered.wav")

    assert len(received) == 1
    assert received[0] is not manifest
    assert received[0].telemetry_root == str(repeat_root)
    expected = {**original, "telemetry_root": str(repeat_root)}
    assert asdict(received[0]) == expected
    assert asdict(manifest) == original
    assert first_render.read_bytes() == b"first render"
    assert not repeat_root.exists()


@pytest.mark.parametrize("path_type", [str, Path], ids=["str", "path"])
def test_repeat_render_accepts_str_and_path_and_cleans_up(
        tmp_path, monkeypatch, path_type):
    from sensetwin.sensors.audio.pbr_engine.render import session

    wav_out = tmp_path / "rendered.wav"
    repeat_path = wav_out.with_name(wav_out.name + ".repeat")
    repeat_root = tmp_path / "repeat-render"
    first_telemetry = tmp_path / "telemetry" / "render" / "first.bin"
    first_telemetry.parent.mkdir(parents=True)
    first_telemetry.write_bytes(b"first render")
    manifest = _repeat_manifest(first_telemetry.parent.parent)
    original = asdict(manifest)
    renderer = object()
    calls = []

    def render(received, output, *, renderer):
        calls.append((asdict(received), received))
        assert received is not manifest
        assert received.telemetry_root == str(repeat_root)
        telemetry = repeat_root / "render" / "repeat.bin"
        telemetry.parent.mkdir(parents=True)
        telemetry.write_bytes(b"repeat render")
        calls.append(("render", output, renderer))
        repeat_path.write_bytes(b"repeat")

    def measure(path, duration):
        calls.append(("measure", path, duration))
        return {"sha256": ["left", "right"]}

    monkeypatch.setattr(session, "run_streaming_render", render)
    monkeypatch.setattr(benchmark_render, "streaming_renderer",
                        lambda _root: renderer)
    monkeypatch.setattr(benchmark_render, "measure_wav", measure)

    digest = benchmark_render._repeat_render(
        tmp_path, manifest, {"n_samples": 480, "sample_rate": 48},
        path_type(wav_out))

    assert digest == ["left", "right"]
    received = calls[0][1]
    expected = {**original, "telemetry_root": str(repeat_root)}
    assert calls == [
        (expected, received), ("render", str(repeat_path), renderer),
        ("measure", repeat_path, 10.)]
    assert not repeat_path.exists()
    assert not repeat_root.exists()
    assert first_telemetry.read_bytes() == b"first render"
    assert asdict(manifest) == original


def test_repeat_render_cleans_up_partial_output_on_failure(tmp_path,
                                                           monkeypatch):
    from sensetwin.sensors.audio.pbr_engine.render import session

    wav_out = tmp_path / "rendered.wav"
    repeat_path = wav_out.with_name(wav_out.name + ".repeat")
    repeat_root = tmp_path / "repeat-render"
    first_telemetry = tmp_path / "telemetry" / "render" / "first.bin"
    first_telemetry.parent.mkdir(parents=True)
    first_telemetry.write_bytes(b"first render")
    manifest = _repeat_manifest(first_telemetry.parent.parent)
    original = asdict(manifest)

    def render(received, output, *, renderer):
        repeat_path.write_bytes(b"partial repeat")
        telemetry = Path(received.telemetry_root) / "render" / "repeat.bin"
        telemetry.parent.mkdir(parents=True)
        telemetry.write_bytes(b"partial repeat telemetry")

    def measure(_path, _duration):
        raise RuntimeError("measurement failed")

    monkeypatch.setattr(session, "run_streaming_render", render)
    monkeypatch.setattr(benchmark_render, "streaming_renderer",
                        lambda _root: object())
    monkeypatch.setattr(benchmark_render, "measure_wav", measure)

    with pytest.raises(RuntimeError, match="measurement failed"):
        benchmark_render._repeat_render(
            tmp_path, manifest, {"n_samples": 480, "sample_rate": 48},
            str(wav_out))

    assert not repeat_path.exists()
    assert not repeat_root.exists()
    assert first_telemetry.read_bytes() == b"first render"
    assert asdict(manifest) == original


def test_long_run_compares_reference_short_peak_in_correct_direction(tmp_path):
    mib = 1024 * 1024
    report = tmp_path / "short.json"
    report.write_text(json.dumps({"resources": {
        "peak_rss_bytes": 100 * mib, "warmup_complete": True},
        "result": {"metrics": {"working_set_bytes": 4096}}}),
        encoding="utf-8")
    result = bounded_evidence(
        {"peak_rss_bytes": 150 * mib}, report,
        {"working_set_bytes": 4096, "warmup_complete": True}, 0)
    assert result["passed"]


def test_sampler_retention_is_capped_by_time_not_input(monkeypatch):
    samples = []
    process = type("Process", (), {"pid": 1})()
    sampler = Sampler(process, 0.)
    monkeypatch.setattr(sampler, "_run_once", lambda: samples.append(1))
    sampler.stop = type("Stop", (), {
        "is_set": lambda self: len(samples) >= MAX_SAMPLES,
        "wait": lambda self, interval: None})()
    sampler._run()
    assert len(samples) == MAX_SAMPLES


def _array_nbytes(metrics):
    return sum(value.nbytes for value in metrics.__dict__.values()
               if isinstance(value, np.ndarray))


def test_pcm_metric_storage_is_independent_of_duration():
    short = PCMMetrics(2, duration_s=18.)
    long = PCMMetrics(2, duration_s=180.)
    assert _array_nbytes(long) == _array_nbytes(short)
    assert short.squares.shape == long.squares.shape == (2,)
    assert short.counts.shape == long.counts.shape == (2,)
    assert short.peaks.shape == long.peaks.shape == (2,)
    assert short.zeroes.shape == long.zeroes.shape == (2,)
    assert short.active_squares.shape == long.active_squares.shape == (2,)
    assert short.active_counts.shape == long.active_counts.shape == (2,)


def test_long_pcm_stream_does_not_grow_retained_or_live_memory():
    block = np.full((2, 1200), .25)
    tracemalloc.start()
    try:
        metrics = PCMMetrics(2)
        for _ in range(32):
            metrics.add(block)
        baseline_bytes = _array_nbytes(metrics)
        baseline_current = tracemalloc.get_traced_memory()[0]
        for _ in range(1024):
            metrics.add(block)
            assert tracemalloc.get_traced_memory()[0] <= (
                baseline_current + 64 * 1024)
        assert _array_nbytes(metrics) == baseline_bytes
        assert metrics.remainder.shape[1] < metrics.width
        assert metrics.position == 32 * block.shape[1] + 1024 * block.shape[1]
    finally:
        tracemalloc.stop()
