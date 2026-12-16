"""Encoded-WAV metrics and additive replay energy reporting."""
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.io import wavfile

from sensetwin.learning.visualization import replay_audio
from sensetwin.learning.visualization import render_driver
from sensetwin.learning.visualization.observation_writer import _audio_blocks
from sensetwin.learning.visualization.replay_observation import _stream_records
from sensetwin.sensors.audio.pbr_engine.core.friction_source import (
    ContinuousFrictionSource,
)
from sensetwin.sensors.audio.pbr_engine.core.observation import (
    DiscreteStrikeEvent,
)
from tests.sensors.audio.test_replay_audio import (
    FakeRenderer, observation, recording,
)


def test_encoded_wav_metrics_quantize_gate_and_time_events(tmp_path):
    audio = np.zeros((2, 4800), dtype=np.float32)
    audio[0, :1200] = 0.5
    audio[1, 2400:3600] = -0.25
    audio[:, 3600:] = 0.0001
    out = tmp_path / "metrics.wav"
    peak = replay_audio._write_wav(out, audio)
    metrics = replay_audio._wav_metrics(out)

    rate, pcm = wavfile.read(out)
    assert rate == 48000 and pcm.shape == (4800, 2)
    assert peak == metrics["peak"] == pytest.approx(0.5)
    assert metrics["peak_dbfs"] == pytest.approx(20 * np.log10(0.5))
    assert metrics["channel_metrics"][1]["peak"] == pytest.approx(0.25)
    expected_rms = np.sqrt(np.mean((pcm.astype(float) / 32768) ** 2))
    assert metrics["full_rms"] == pytest.approx(expected_rms)
    gated = metrics["gated"]
    assert gated["window_count"] == 2
    assert gated["duration_s"] == pytest.approx(0.05)
    assert gated["fraction"] == pytest.approx(0.5)
    assert gated["rms"] == pytest.approx(
        np.sqrt((0.5 ** 2 + 0.25 ** 2) / 4))

    source = observation(n=4800)
    source.duration_s = 0.1
    events = replay_audio._event_metrics(source.events, source.duration_s)
    assert events["in_clip_count"] == 0
    assert events["first_time_s"] is None
    events = replay_audio._event_metrics(source.events, 0.5)
    assert events["first_time_s"] == events["last_time_s"] == 0.25
    assert events["times_s"] == [0.25]


def test_encoded_silence_metrics_are_legal(tmp_path):
    out = tmp_path / "silence.wav"
    assert replay_audio._write_wav(out, np.zeros((2, 4800))) == 0.0
    metrics = replay_audio._wav_metrics(out)
    assert metrics["peak"] == metrics["full_rms"] == 0.0
    assert metrics["peak_dbfs"] is None
    assert metrics["full_rms_dbfs"] is None
    assert metrics["gated"]["rms_dbfs"] is None
    assert metrics["gated"]["fraction"] == 0.0


def _friction_source():
    return ContinuousFrictionSource(
        source_id="pair", member_a="A", port_a="A.p",
        member_b="B", port_b="B.p", start_s=0.0, end_s=0.03,
        n_samples=2, sample_times_s=np.array([0.0, 0.01]),
        normal=np.tile((0.0, 0.0, 1.0), (2, 1)),
        normal_load_n=np.ones(2), slip_speed_m_s=np.ones(2),
        power_w=np.array([10.0, 20.0]), material_a="steel",
        material_b="steel", segment_id="segment", provenance="test",
        tangential_force_world_n=np.tile((1.0, 0.0, 0.0), (2, 1)),
        position_world_m=np.zeros((2, 3)),
    )


def _modal_metadata():
    row = {"input_work_j": 2.0, "radiated_energy_j": 1.0,
           "nonradiative_loss_j": 0.5, "vibration_energy_j": 0.5,
           "audited_samples": 100, "max_work_ratio": 1.0}
    return {"modal_energy": {"A": row},
            "friction_input_work_j": 1.5, "impact_input_work_j": 0.5}


def test_allowance_distinguishes_captured_resampled_and_actual_work():
    source = _friction_source()
    obs = SimpleNamespace(friction_sources=(source,), n_samples=1440)
    audit = replay_audio._energy_audit(obs, _modal_metadata())

    assert audit["captured_friction_work_j"] == pytest.approx(0.15)
    assert audit["friction_work_allowance_j"] == pytest.approx(0.5)
    assert audit["friction_input_work_j"] == 1.5
    assert audit["impact_input_work_j"] == 0.5
    assert audit["modal_input_work_j"] == 2.0
    assert audit["balance_residual_j"] == pytest.approx(0.0)
    utilization = audit["allowance_utilization"]
    assert utilization["available"]
    assert utilization["ratio"] == pytest.approx(1.5 / 0.5)
    assert utilization["renderer_max_work_ratio"] == 1.0


def test_unavailable_or_zero_allowance_never_claims_funding():
    obs = SimpleNamespace(friction_sources=(), n_samples=1440)
    metadata = _modal_metadata()
    metadata.pop("friction_input_work_j")
    audit = replay_audio._energy_audit(obs, metadata)
    assert audit["allowance_utilization"]["ratio"] is None
    assert audit["allowance_utilization"]["reason"] == (
        "friction_work_unavailable")
    metadata["friction_input_work_j"] = 0.0
    audit = replay_audio._energy_audit(obs, metadata)
    assert not audit["allowance_utilization"]["available"]
    reason = audit["allowance_utilization"]["reason"]
    assert reason == "zero_friction_allowance"


def test_applied_zero_work_overrides_nonempty_base_fallback():
    obs = SimpleNamespace(
        friction_sources=(_friction_source(),), n_samples=1440)
    metadata = {"captured_work_j": 0.0, "allowance_work_j": 0.0,
                "friction_input_work_j": 0.0}
    audit = replay_audio._energy_audit(obs, metadata)
    assert audit["captured_friction_work_j"] == 0.0
    assert audit["friction_work_allowance_j"] == 0.0
    reason = audit["allowance_utilization"]["reason"]
    assert reason == "zero_friction_allowance"


def test_render_report_is_additive_and_accepts_legal_silence(tmp_path):
    class SilentRenderer(FakeRenderer):
        def __init__(self):
            self.calls = 0

        def render_stream_window(self, obs):
            self.calls += 1
            metadata = _modal_metadata() if self.calls == 1 else {}
            return np.zeros((2, obs.n_samples), dtype=np.float32), metadata

    artifact = tmp_path / "obs.npz"
    source = observation()
    replay_audio.save_observation_artifact(
        source, artifact, stream_records=iter(_stream_records(source)),
        audio_blocks=iter(_audio_blocks(source)))
    with replay_audio.open_observation_artifact(artifact, tail_s=0) as reader:
        result = replay_audio.render_replay_audio(
            recording(), reader, tmp_path / "legal.wav",
            renderer=SilentRenderer())
    assert result["peak"] == 0.0
    assert result["wav"]["gated"]["fraction"] == 0.0
    assert result["events"] == result["events_summary"]["count"] == 1
    assert result["push_onset"] == 0
    assert result["contact_event_count"] == 0
    assert result["automatic_contacts"] == {
        "contact_event_count": 0, "push_onset": 0}
    assert result["energy_audit"]["modal_input_work_j"] == 2.0
    json_keys = {"sample_rate", "duration", "peak", "events", "wav",
                 "events_summary", "energy_audit", "render_metadata"}
    assert json_keys <= result.keys()


def _applied_manifest(metrics):
    return {
        "path": "apply.jsonl", "observation_path": "observation.npz",
        "contacts_path": "contacts.npz", "input_hash": "input",
        "policy_hash": "policy", "code_hash": "code", "sample_rate": 48000,
        "n_samples": 4800, "channel_count": 2,
        "window": {"core_s": 0.1, "pre_roll_s": 0.0, "tail_s": 0.0},
        "event_count": 0, "friction_chunk_count": 0, "metrics": metrics,
    }


def _install_applied_window(monkeypatch, source, metrics, *, events=()):
    window = SimpleNamespace(
        observation=source, start_sample=0, stop_sample=source.n_samples,
        pre_roll_start_sample=0, tail_stop_sample=source.n_samples,
        friction_chunks=(), events=events, metrics=metrics)
    monkeypatch.setattr(
        render_driver, "_open_render",
        lambda manifest: ("input", "apply", None))
    monkeypatch.setattr(
        render_driver, "_bounded_windows", lambda *args: iter((window,)))


@pytest.mark.parametrize("precomputed", [False, True])
def test_replay_summary_uses_applied_work_and_onset_metrics(
        tmp_path, monkeypatch, precomputed):
    metrics = {"captured_work_j": 0.277899, "allowance_work_j": 0.5,
               "active_friction_samples": 4800, "push_onset_count": 1,
               "motion_unknown_count": 0}
    supplied = dict(metrics)
    if precomputed:
        supplied.update(event_count=6, push_onset_count=5)
    source = observation(n=4800)
    source.duration_s = 0.1
    source.events = [DiscreteStrikeEvent(0.01, 0.01)]
    source.friction_sources = (_friction_source(),)
    events = (SimpleNamespace(payload={"kind": "impact"}),
              SimpleNamespace(payload={"kind": "push_onset"}))
    _install_applied_window(monkeypatch, source, metrics, events=events)
    out = tmp_path / "applied.wav"
    result = render_driver.finalize_observation_render(
        SimpleNamespace(scene=source), out, renderer=FakeRenderer(),
        apply_manifest=_applied_manifest(supplied))

    empty = observation(n=4800)
    empty.duration_s = 0.1
    empty.events.clear()
    reader = SimpleNamespace(scene=empty)
    monkeypatch.setattr(
        replay_audio, "finalize_observation_render",
        lambda *args, **kwargs: result)
    summary = replay_audio._render_observation(
        reader, out, renderer=FakeRenderer())

    audit = summary["energy_audit"]
    assert audit["captured_friction_work_j"] == pytest.approx(0.277899)
    assert audit["friction_work_allowance_j"] == pytest.approx(0.5)
    pushes = 5 if precomputed else 1
    contacts = 6 if precomputed else 2
    assert result.push_onset_count == summary["push_onset"] == pushes
    assert summary["events_summary"]["push_onset"] == pushes
    assert result.contact_event_count == contacts
    assert summary["contact_event_count"] == contacts
    assert summary["events"] == summary["events_summary"]["count"] == 1
    assert summary["automatic_contacts"]["push_onset"] == pushes
    automatic_contacts = summary["automatic_contacts"]
    assert automatic_contacts["contact_event_count"] == contacts


def test_automatic_render_without_applied_excitation_still_fails(
        tmp_path, monkeypatch):
    source = observation(n=4800)
    source.duration_s = 0.1
    source.events.clear()
    _install_applied_window(monkeypatch, source, {})
    out = tmp_path / "unexcited.wav"
    with pytest.raises(ValueError, match="no finite excitation"):
        render_driver.finalize_observation_render(
            SimpleNamespace(scene=source), out, renderer=FakeRenderer(),
            apply_manifest=_applied_manifest({}))
    assert not out.exists()
