"""Render compatibility with WAV-free bounded apply evidence."""
import json
from types import SimpleNamespace

from scripts import benchmark_sonic_collide as benchmark
from scripts import benchmark_sonic_collide_reporting as reporting
from scripts.benchmark_sonic_collide_checks import cache_checks


def test_render_uses_no_wav_bounded_report_for_repeat(tmp_path, monkeypatch):
    from sensetwin.learning.visualization import replay_audio
    from sensetwin.sensors.audio import (
        automatic_contact_io, automatic_contact_stream,
    )
    from sensetwin.sensors.audio.automatic_contact_stream_apply import (
        ApplyManifest,
    )

    manifest = ApplyManifest(
        path="apply.jsonl", observation_path="observation.npz",
        contacts_path="contacts.npz", telemetry_root="telemetry",
        input_hash="input", policy_hash="policy", code_hash="code",
        sample_rate=48000., n_samples=96000, channel_count=2,
        window={"core_s": .1, "pre_roll_s": 0., "tail_s": 0.},
        event_count=2, friction_chunk_count=3, metrics={"window_count": 2})
    reference = tmp_path / "bounded.json"
    reference.write_text(json.dumps({
        "resources": {"peak_rss_bytes": 4096, "warmup_complete": True},
        "result": {"metrics": {"working_set_bytes": 4096,
                               "warmup_complete": True}}}), encoding="utf-8")
    monkeypatch.setattr(automatic_contact_io, "open_automatic_contacts",
                        lambda _path: object())
    monkeypatch.setattr(replay_audio, "open_observation_artifact",
                        lambda _path: SimpleNamespace(scene=SimpleNamespace(
                            group_objects=[])))
    monkeypatch.setattr(automatic_contact_stream, "run_streaming_apply",
                        lambda *_args, **_kwargs: manifest)
    monkeypatch.setattr(benchmark, "_peak_rss_bytes", lambda: 4096)
    monkeypatch.setattr(reporting, "peak_rss_bytes", lambda: 4096)
    monkeypatch.setattr(reporting, "working_set_bytes", lambda: 4096)
    captured = {}

    def render(*_args):
        captured["repeat"] = _args[-1]
        return {"sha256": ["a", "b"]}, {}, ["a", "b"], {"metrics": {
            "working_set_bytes": 4096, "warmup_complete": True,
            "cache_total_limit_bytes": 64 * 1024 * 1024}}

    monkeypatch.setattr(benchmark, "render_and_validate", render)
    monkeypatch.setattr(benchmark, "telemetry_audit", lambda *_args: (
        {}, cache_checks([])))
    result = benchmark._measure_in_root(
        tmp_path, tmp_path / "artifacts", True, tmp_path / "rendered.wav",
        True, reference)

    assert captured["repeat"] is True
    assert result["reference_pcm_sha256"] is None
    assert result["bounded"]["passed"] is True
    assert result["bounded"]["processing_bytes"] == [4096, 4096]
    assert result["per_channel_sha256"] == ["a", "b"]
    assert result["repeat_run_sha256"] == ["a", "b"]
