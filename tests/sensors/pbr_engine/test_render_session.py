"""Bounded session state, PCM continuity, seek and atomic publication."""
from __future__ import annotations

from copy import copy
from dataclasses import dataclass, field
import hashlib
from types import SimpleNamespace

import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.render.native_batch import (
    NativeBatch, PbrJobKind, make_job,
)
from sensetwin.sensors.audio.pbr_engine.render.session import RenderSession
from test_native_parity import native_lib


@dataclass
class Window:
    n_samples: int
    drive: np.ndarray
    pre_roll_start_sample: int = 0
    microphones: tuple = ()
    microphone_frames: tuple = ()
    group_objects: tuple = ()
    friction_sources: tuple = ()
    acoustic_frame: object = None
    duration_s: float = 1.0
    _stream_pre_roll: int = 0
    _stream_core_count: int = 0
    _stream_span: tuple = (0, 0)


class ModalRenderer:
    """One exact discrete oscillator carrying q/v between render windows."""

    def __init__(self):
        self.modal_state = {("g", ("m",)): (np.array([0.0]), np.array([0.0]))}
        self.calls = 0

    def render_stream_window(self, obs):
        self.calls += 1
        q, v = (float(item[0]) for item in
                self.modal_state[("g", ("m",))])
        audio = np.zeros((1, obs.n_samples))
        first, stop = obs._stream_span
        for at in range(first, stop):
            u = float(obs.drive[at])
            accel = u - q - 0.01 * v
            v += accel
            q += v
            audio[0, at] = q
        self.modal_state[("g", ("m",))] = (
            np.array([q]), np.array([v]))
        return audio, {}


def _window(total, start, stop, pre, tail, impulse=600):
    first, last = max(0, start - pre), min(total, stop + tail)
    drive = np.zeros(last - first)
    if first <= impulse < last:
        drive[impulse - first] = 1.0
    return Window(
        last - first, drive, first, _stream_pre_roll=start - first,
        _stream_core_count=stop - start,
        _stream_span=(start - first, stop - first))


def _render(tmp_path, core, pre=480, tail=960):
    renderer = ModalRenderer()
    session = RenderSession(renderer, tmp_path / "out.wav", channels=1)
    position = 0
    with session.begin() as writer:
        for start in range(0, 14400, core):
            stop = min(14400, start + core)
            obs = _window(14400, start, stop, pre, tail)
            actual_pre = start - obs.pre_roll_start_sample
            pcm = session.render_window(obs, start,
                                        pre_roll_samples=actual_pre,
                                        core_count=stop - start)
            writer.write_window(pcm, position)
            session.metrics.add(pcm, position, session.checksum())
            position += pcm.shape[1]
            session.position += pcm.shape[1]
        assert position == 14400
        last = _window(14400, 14400, 14400, 0, tail)
        pcm = session.flush_tail(last)
        writer.write_window(pcm, position)
        session.metrics.add(pcm, position, session.checksum())
        position += pcm.shape[1]
        session.position += pcm.shape[1]
        writer.commit()
    return session, position


def test_window_splits_match_single_bounded_reference_and_tail(tmp_path):
    whole = ModalRenderer()
    obs = _window(14400, 0, 14400, 0, 0)
    reference, _ = whole.render_stream_window(obs)
    first, count = _render(tmp_path / "a", 4800)
    second, _ = _render(tmp_path / "b", 2400)
    from wave import open as wave_open
    with wave_open(str(tmp_path / "a/out.wav")) as source:
        pcm = np.frombuffer(source.readframes(source.getnframes()),
                            dtype="<i2")
    expected = np.rint(reference[0, :14400] * 32767.0).astype("<i2")
    np.testing.assert_array_equal(pcm[:14400], expected)
    assert count == 14400
    assert first.checksum() == second.checksum()
    assert first.metrics.as_dict()["pcm_sha256"] == second.metrics.as_dict()[
        "pcm_sha256"]
    assert first.metrics.sample_count == count


def test_stop_restart_seek_and_checksum(tmp_path):
    session = RenderSession(ModalRenderer(), tmp_path / "x.wav", channels=1)
    session.stop()
    assert session.stopped
    session.restart()
    assert not session.stopped and session.position == 0
    session.seek(0)
    assert session.checksum() == hashlib.sha256().hexdigest()
    with pytest.raises(ValueError, match="requires explicit replay state"):
        session.seek(10)


def test_failure_does_not_publish_or_leave_partial(tmp_path):
    path = tmp_path / "bad.wav"
    session = RenderSession(ModalRenderer(), path, channels=1)
    with pytest.raises(ValueError, match="non-finite"):
        with session.begin() as writer:
            writer.write_window(np.full((1, 4), np.nan), 0)
    assert not path.exists()
    assert not list(tmp_path.glob("*.partial"))


def test_native_forced_state_continuity(native_lib):
    modes = np.array([[200.0, 0.2, 1.0, 1.0]])
    drive = np.sin(np.arange(240) * 0.17).reshape(1, -1)
    state = (None, None)
    pieces = []
    for chunk in np.array_split(drive, 2, axis=1):
        audio = np.zeros(chunk.shape[1])
        final_q, final_v = np.zeros(1), np.zeros(1)
        job = make_job(
            PbrJobKind.FORCED_AUDIO, modes=modes, n_modes=1,
            forcing_tracks=chunk, out_audio=audio,
            initial_q=state[0], initial_v=state[1],
            final_q=final_q, final_v=final_v, n_samples=chunk.shape[1])
        NativeBatch(native_lib).run([job])
        pieces.append(audio)
        state = final_q, final_v
    full = np.zeros(drive.shape[1])
    job = make_job(PbrJobKind.FORCED_AUDIO, modes=modes, n_modes=1,
                   forcing_tracks=drive, out_audio=full,
                   final_q=np.zeros(1), final_v=np.zeros(1),
                   n_samples=drive.shape[1])
    NativeBatch(native_lib).run([job])
    np.testing.assert_array_equal(np.concatenate(pieces), full)


def test_old_abi_version_is_rejected(native_lib):
    import ctypes as C
    from sensetwin.sensors.audio.pbr_engine.render import native_batch as abi
    modes = np.array([[200., .2, 1., 1.]])
    job = make_job(PbrJobKind.FORCED_AUDIO, modes=modes,
                   n_modes=1, forcing_tracks=np.zeros((1, 2)),
                   out_audio=np.zeros(2), final_q=np.zeros(1),
                   final_v=np.zeros(1), n_samples=2)
    descriptors = (abi.PbrJob * 1)(job)
    statuses = np.zeros(1, dtype=np.int32)
    options = abi.PbrBatchOptions(8, 1)
    batch = abi.NativeBatch(native_lib)
    code = batch._run_jobs(descriptors, 1, C.byref(options),
                           statuses.ctypes.data_as(abi.Int32Ptr))
    assert code == -1
    np.testing.assert_array_equal(statuses, -1)


def test_streaming_manifest_has_fixed_metrics(tmp_path, monkeypatch):
    from sensetwin.sensors.audio.pbr_engine.render.session import (
        run_streaming_render,
    )
    artifact = tmp_path / "obs.npz"
    artifact.write_bytes(b"bounded-observation")
    manifest = {"path": "", "observation_path": str(artifact),
                "policy_hash": "p", "code_hash": "", "sample_rate": 48000,
                "channel_count": 1, "n_samples": 48000,
                "window": {"core_s": 1.0, "pre_roll_s": 0.0,
                           "tail_s": 0.0}}
    from contextlib import nullcontext
    from sensetwin.learning.visualization import observation_reader
    opened = Window(48000, np.zeros(48000))
    opened.pre_roll_start_sample = 0
    opened.start_sample = 0
    opened.observation = opened
    opened.events = (SimpleNamespace(time_s=0.0, energy_j=1.0),)
    opened.stop_sample = 24000
    reader = type("Reader", (), {"iter_windows": lambda self: iter(
        (opened,))})()
    monkeypatch.setattr(observation_reader, "open_observation_artifact",
                        lambda *args, **kwargs: nullcontext(reader))
    result = run_streaming_render(manifest, tmp_path / "out.wav",
                                  renderer=ModalRenderer())
    required = {
        "peak_dbfs", "rms_dbfs", "active_friction_rms_dbfs",
        "active_friction_peak_dbfs", "friction_silence_ratio",
        "energy_balance_residual_j", "radiated_energy_j",
        "working_set_bytes", "warmup_complete",
        "active_friction_window_count", "active_friction_contiguous_runs",
        "device_count", "fallback_count", "pcm_sha256", "window_count",
        "state_checksum",
        "cache_entries", "cache_bytes", "pair_plans", "facet_plans",
        "cache_limit_bytes", "pair_plan_limit", "facet_plan_limit",
        "cache_entry_limit", "cache_budget_count",
        "cache_total_limit_bytes",
    }
    assert required <= set(result.metrics)
    assert result.sample_count == result.metrics["sample_count"] == 48000
    assert result.metrics["warmup_complete"] is False
    assert result.metrics["cache_limit_bytes"] == 64 * 1024 * 1024
    assert result.metrics["pair_plan_limit"] == 64
    assert result.metrics["facet_plan_limit"] == 16
    assert result.apply_hash == ""
    assert result.metrics["active_friction_window_count"] == 0
    assert result.metrics["active_friction_contiguous_runs"] == 0
    assert result.metrics["friction_silence_ratio"] == 0.0


def test_final_tail_is_clipped_to_episode(tmp_path):
    renderer = ModalRenderer()
    session = RenderSession(renderer, tmp_path / "tail.wav", channels=1)
    obs = _window(14400, 0, 4800, 0, 5000)
    with session.begin() as writer:
        core = session.render_window(obs, 0, core_count=4800)
        writer.write_window(core, 0)
        session.position = 4800
        tail = session.flush_tail(obs)[:, :4000]
        writer.write_window(tail, 4800)
        writer.commit()
    assert tail.shape == (1, 4000)
    assert 4800 + tail.shape[1] == 8800


def test_apply_manifest_hashes_and_four_argument_transformer(
        tmp_path, monkeypatch):
    from contextlib import nullcontext
    from unittest.mock import Mock
    from sensetwin.learning.visualization import observation_reader
    from sensetwin.sensors.audio import automatic_contact_io
    from sensetwin.sensors.audio import automatic_contact_apply
    from sensetwin.sensors.audio.pbr_engine.render.session import (
        run_streaming_render,
    )
    contacts = tmp_path / "contacts.npz"
    contacts.write_bytes(b"contacts")
    telemetry = tmp_path / "telemetry"
    telemetry.mkdir()
    apply_path = telemetry / "manifest.jsonl"
    apply_path.write_text("{}\n")
    obs_path = tmp_path / "obs.npz"
    obs_path.write_bytes(b"observation")
    opened = Window(48000, np.zeros(48000))
    opened.observation = opened
    opened.events = ()
    opened.start_sample = 0
    opened.stop_sample = 48000
    reader = type("Reader", (), {"iter_windows": lambda self: iter(
        (opened,))})()
    monkeypatch.setattr(observation_reader, "open_observation_artifact",
                        lambda *args, **kwargs: nullcontext(reader))
    contacts_reader = SimpleNamespace(validate_for_replay=Mock())
    monkeypatch.setattr(automatic_contact_io, "open_automatic_contacts",
                        lambda path: contacts_reader)
    calls = []

    class Transformer:
        def __init__(self, *args):
            calls.append(args)

        def iter_windows(self):
            return iter((opened,))

    monkeypatch.setattr(automatic_contact_apply, "StreamingApplyTransformer",
                        Transformer, raising=False)
    manifest = {"path": str(apply_path), "contacts_path": str(contacts),
                "observation_path": str(obs_path), "code_hash": "code",
                "telemetry_root": str(telemetry), "policy_hash": "p",
                "input_hash": hashlib.sha256(contacts.read_bytes()).hexdigest(),
                "sample_rate": 48000, "channel_count": 1, "n_samples": 48000,
                "window": {"core_s": 1., "pre_roll_s": 0., "tail_s": 0.}}
    result = run_streaming_render(manifest, tmp_path / "out.wav",
                                  renderer=ModalRenderer())
    contacts_reader.validate_for_replay.assert_called_once_with(48000, 48000)
    assert len(calls) == 1 and len(calls[0]) == 4
    assert result.input_hash == manifest["input_hash"]
    assert result.apply_hash == hashlib.sha256(
        apply_path.read_bytes()).hexdigest()
