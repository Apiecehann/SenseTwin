"""Shared bounded replay finalization, provenance and isolation contracts."""
from contextlib import contextmanager
from dataclasses import fields
import hashlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from sensetwin.learning.visualization import observation_reader, replay_audio
from sensetwin.learning.visualization import render_driver
from sensetwin.sensors.audio import automatic_contact_io
from tests.sensors.audio.test_replay_audio import (
    FakeRenderer, _artifact, observation, recording,
)


def _automatic_contacts(tmp_path, monkeypatch):
    path = tmp_path / "automatic_contacts.npz"
    path.write_bytes(b"recorded contacts")
    manifest = {"policy_hash": "policy", "code_hash": "code"}
    reader = SimpleNamespace(manifest=manifest)
    monkeypatch.setattr(automatic_contact_io, "open_automatic_contacts",
                        lambda _path: reader)
    return path, manifest


def _observe_without_apply(monkeypatch):
    def applied(_reader, manifest, _sinks):
        with observation_reader.open_observation_artifact(
                manifest["observation_path"], **manifest["window"]) as reader:
            yield from reader.iter_windows()
    monkeypatch.setattr(render_driver, "_iter_applied", applied)


def _record_telemetry_roots(monkeypatch):
    roots = []
    original = render_driver._sinks

    @contextmanager
    def sinks(manifest):
        roots.append(Path(manifest["telemetry_root"]))
        with original(manifest) as opened:
            yield opened
    monkeypatch.setattr(render_driver, "_sinks", sinks)
    return roots


def test_automatic_quiet_lead_in_is_legal_and_output_is_repeatable(
        tmp_path, monkeypatch):
    artifact = _artifact(tmp_path, observation())
    automatic, contacts_manifest = _automatic_contacts(tmp_path, monkeypatch)
    _observe_without_apply(monkeypatch)
    roots = _record_telemetry_roots(monkeypatch)
    renderer = FakeRenderer()
    out = tmp_path / "rendered.wav"
    with replay_audio.open_observation_artifact(
            artifact, core_s=.1, tail_s=0) as reader:
        first = replay_audio.render_replay_audio(
            recording(), reader, out, renderer=renderer,
            automatic=automatic)
    assert first["render_metadata"]["window_count"] >= 2
    assert first["events"] == 1
    assert first["render_metadata"]["input_hash"] == hashlib.sha256(
        automatic.read_bytes()).hexdigest()
    assert first["render_metadata"]["policy_hash"] == "policy"
    assert first["render_metadata"]["code_hash"] == "code"
    initial = out.read_bytes()
    with replay_audio.open_observation_artifact(
            artifact, core_s=.1, tail_s=0) as reader:
        replay_audio.render_replay_audio(
            recording(), reader, out, renderer=renderer,
            automatic=automatic)
    assert out.read_bytes() == initial
    assert roots[0] != roots[1]
    assert all(not root.exists() for root in roots)
    assert {path.name for path in tmp_path.iterdir()} == {
        artifact.name, automatic.name, out.name}
    assert contacts_manifest == {"policy_hash": "policy", "code_hash": "code"}


def test_automatic_without_real_excitation_still_rejects(
        tmp_path, monkeypatch):
    source = observation()
    source.events.clear()
    artifact = _artifact(tmp_path, source)
    automatic, _ = _automatic_contacts(tmp_path, monkeypatch)
    _observe_without_apply(monkeypatch)
    out = tmp_path / "silent.wav"
    with replay_audio.open_observation_artifact(artifact) as reader:
        with pytest.raises(ValueError, match="no finite excitation"):
            replay_audio.render_replay_audio(
                recording(), reader, out,
                renderer=FakeRenderer(), automatic=automatic)
    assert not out.exists()


def test_leading_silence_skip_requires_zero_drive_and_empty_state():
    from sensetwin.learning.visualization.render_validation import (
        silent_leading_window,
    )
    from sensetwin.sensors.audio.pbr_engine.render.session import RenderSession

    source = observation()
    source.events.clear()
    source.friction_sources = ()
    for item in fields(source):
        if item.name.endswith("_48k"):
            getattr(source, item.name).fill(0.0)
    assert silent_leading_window(source, {})
    assert not silent_leading_window(source, {"bank": (np.zeros(1),)})
    source.events.append(observation().events[0])
    assert not silent_leading_window(source, {})

    renderer = SimpleNamespace(_stream_batch_count=3)
    session = RenderSession(renderer, "unused.wav", channels=2)
    audio = session.render_silent_window(4)
    assert audio.shape == (2, 4) and not audio.any()
    assert session.window_count == 1
    assert renderer._stream_batch_count == 4


def test_apply_skips_new_core_at_observation_end():
    from sensetwin.sensors.audio import automatic_contact_apply
    from sensetwin.sensors.audio.automatic_contact_apply_stream import (
        StreamingApplyTransformer,
    )
    assert automatic_contact_apply.StreamingApplyTransformer is (
        StreamingApplyTransformer)
    transformer = object.__new__(StreamingApplyTransformer)
    transformer.observation_reader = SimpleNamespace(duration_s=.2)
    window = SimpleNamespace(
        start_sample=6, batches=(SimpleNamespace(duration_s=1 / 30.),))
    assert not transformer._within_observation(window)
    window.start_sample = 5
    assert transformer._within_observation(window)


def test_render_provenance_includes_shared_finalization_helpers():
    from sensetwin.sensors.audio.automatic_contact_provenance import (
        source_identity,
    )
    files = source_identity("render")["files"]
    assert "sensetwin/learning/visualization/render_driver.py" in files
    assert "sensetwin/learning/visualization/render_validation.py" in files
    assert "sensetwin/learning/visualization/render_driver_metrics.py" in files
