"""Formal bounded-render mode reuses the same bounded reader clock."""
from types import SimpleNamespace

from scripts import benchmark_sonic_collide as benchmark
from scripts import benchmark_sonic_collide_reporting as reporting
from scripts.benchmark_sonic_collide_checks import cache_checks
from scripts.benchmark_sonic_collide_repeat import (
    RepeatingContacts, RepeatingObservation,
)
from tests.sensors.pbr_engine.test_benchmark_sonic_collide_bounded import (
    _Contacts, _Observation,
)


def test_bounded_render_repeats_both_readers_and_reports_clock(
        tmp_path, monkeypatch):
    for name in ("audio_observation.npz", "automatic_contacts.npz"):
        (tmp_path / name).write_bytes(b"artifact")
    from sensetwin.learning.visualization import replay_audio
    from sensetwin.sensors.audio import (
        automatic_contact_io, automatic_contact_stream,
    )
    from sensetwin.sensors.audio.automatic_contact_stream_apply import (
        ApplyManifest,
    )
    contacts, observation, metadata = benchmark.repeat_artifact_readers(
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

    def render(*_args):
        return {"sha256": ["a", "b"]}, {}, None, {"metrics": {
            "cache_total_limit_bytes": 64 * 1024 * 1024}}

    monkeypatch.setattr(automatic_contact_stream, "run_streaming_apply", apply)
    monkeypatch.setattr(benchmark, "render_and_validate", render)
    monkeypatch.setattr(benchmark, "observation_ports", lambda _scene: set())
    monkeypatch.setattr(benchmark, "telemetry_audit", lambda *_args: (
        {}, cache_checks([])))
    result = benchmark._measure_in_root(
        tmp_path, tmp_path / "artifacts", True, tmp_path / "rendered.wav",
        False, None, bounded_render_seconds=.4)

    assert isinstance(received["contacts"], RepeatingContacts)
    assert isinstance(received["observation"], RepeatingObservation)
    assert result["bounded_render"] == metadata
    assert result["bounded_apply"] == metadata
    assert result["metrics"]["sample_count"] == 19200
    args = SimpleNamespace(render=True, bounded_render_seconds=.4,
                           wav_out=tmp_path / "rendered.wav",
                           sample_interval=.1, cap_seconds=10.)
    report = reporting.build_report(args, tmp_path, 1., False, [], {
        "ok": True, "result": result})
    assert report["bounded_render_seconds"] == .4
