"""Bounded streaming render driver and provenance validation."""
from __future__ import annotations

import hashlib
from dataclasses import replace
from pathlib import Path

from sensetwin.sensors.audio.pbr_engine.render.manifest import (
    RenderManifest, add_applied_metrics, build_manifest)
from sensetwin.sensors.audio.pbr_engine.render.session import (
    RenderSession)
from .render_driver_metrics import (
    active_friction as _active_friction,
    contact_event_counts as _contact_event_counts,
    event_count as _event_count,
    window_energy as _window_energy,
)
from .render_validation import (
    finalization_manifest as _finalization_manifest,
    observation_context as _observation_context,
    telemetry_context as _telemetry_context,
    validate_first_window, validate_observation_structure,
    silent_leading_window,
    validate_window_excitation as _validate_window_excitation,
)

def _render_factory(renderer=None):
    if renderer is not None:
        return renderer
    from sensetwin.sensors.audio.online_pbr import _renderer
    return _renderer()


def _session_renderer(renderer, reader):
    from sensetwin.sensors.audio.strict_session import session_renderer
    from sensetwin.sensors.audio.online_pbr import contact_renderer

    if reader is None and renderer is None:
        return contact_renderer()
    return session_renderer(_render_factory(renderer))


def run_streaming_render(apply_manifest, pcm_path, *, renderer=None,
                         on_pcm=None) -> RenderManifest:
    """Consume bounded applied windows and atomically publish ordered PCM."""
    manifest = apply_manifest
    input_hash, apply_hash, reader = _open_render(manifest)
    session = RenderSession(
        _session_renderer(renderer, reader), pcm_path,
        sample_rate=_value(manifest, "sample_rate"),
        channels=_value(manifest, "channel_count"))
    session.statistical_friction = False
    session.friction_mode = ("bilateral_modal" if _value(manifest, "path")
                             else "statistical")
    session.contact_event_count = 0
    session.push_onset_count = 0
    with session.begin() as writer:
        writer.on_pcm = on_pcm
        last = _consume_windows(session, writer, manifest, reader)
        _check_length(session, _value(manifest, "n_samples"))
        _flush_tail(session, writer, last, _value(manifest, "n_samples"))
        session.checksum()
        writer.commit()
    result = build_manifest(
        session, input_hash, apply_hash, str(_value(manifest, "policy_hash")),
        str(_value(manifest, "code_hash")), session.event_count,
        session.friction_chunk_count)
    _measured_metrics(session.renderer, result)
    return add_applied_metrics(
        result, _metrics(manifest), getattr(last, "metrics", {}),
        session.contact_event_count, session.push_onset_count)


def _measured_metrics(renderer, result):
    from sensetwin.sensors.audio.strict_session import PointHistory

    if isinstance(renderer, PointHistory):
        _point_metrics(renderer.energy, result)
        if renderer.report is not None:
            result['rigid_diagnostic'] = renderer.report.result()


def _point_metrics(energy, result):
    metrics = result.metrics
    unknown = (key for key in metrics if key.endswith("_j"))
    metrics.update(dict.fromkeys(unknown))
    result["measured_points"] = True
    if energy is not None:
        metrics.update(energy.metrics())


def finalize_observation_render(observation, pcm_path, *, renderer=None,
                                automatic=None, apply_manifest=None,
                                on_pcm=None):
    """Render one duration-bounded observation with isolated telemetry."""
    if apply_manifest is not None:
        return _finalize_applied(
            observation, pcm_path, apply_manifest, renderer, on_pcm)
    context = _observation_context(observation)
    with context as opened:
        validate_observation_structure(opened.scene)
        if automatic is None:
            validate_first_window(opened)
        manifest = _finalization_manifest(opened, automatic)
        with _telemetry_context(manifest) as bounded:
            return run_streaming_render(
                bounded, pcm_path, renderer=renderer, on_pcm=on_pcm)


def _finalize_applied(observation, pcm_path, manifest, renderer, on_pcm):
    with _observation_context(observation) as opened:
        validate_observation_structure(opened.scene)
    return run_streaming_render(
        manifest, pcm_path, renderer=renderer, on_pcm=on_pcm)


def _open_render(manifest):
    from sensetwin.sensors.audio.automatic_contact_io import (
        open_automatic_contacts)
    input_hash, apply_hash = _hashes(manifest)
    reader = None
    if _value(manifest, "path"):
        reader = open_automatic_contacts(_value(manifest, "contacts_path"))
        if not hasattr(reader, "replay_batches"):
            reader.validate_for_replay(
                _value(manifest, "n_samples"), _value(manifest, "sample_rate"))
    return input_hash, apply_hash, reader


def _hashes(manifest):
    if not _value(manifest, "path"):
        return (_file_hash(Path(_value(manifest, "observation_path"))), "")
    input_hash = _file_hash(Path(_value(manifest, "contacts_path")))
    if input_hash != _value(manifest, "input_hash"):
        raise ValueError("automatic contact input hash mismatch")
    return input_hash, _apply_hash(manifest, input_hash)


def _apply_hash(manifest, input_hash):
    path = Path(_value(manifest, "path"))
    if path == Path(_value(manifest, "contacts_path")):
        return input_hash
    return _file_hash(path)


def _consume_windows(session, writer, manifest, reader):
    last = None
    excited = False
    expected = int(_value(manifest, "n_samples"))
    for window in _bounded_windows(reader, manifest, expected):
        active = _validate_window_excitation(window.observation)
        excited = active or excited
        last = window
        _render_one(session, writer, window)
    if reader is None and not excited:
        raise ValueError("audio observation has no finite excitation input")
    return last


def _bounded_windows(reader, manifest, expected):
    with _sinks(manifest) as sinks:
        for window in _iter_applied(reader, manifest, sinks):
            bounded = _bounded_window(window, expected)
            if bounded is not None:
                yield bounded


def _bounded_window(window, expected):
    if window.start_sample >= expected:
        return None
    if window.stop_sample <= expected:
        return window
    return replace(window, stop_sample=expected)


def _render_one(session, writer, window) -> None:
    audio = _pressure(session, window)
    if session.statistical_friction:
        _add_friction_activity(session, window, audio)
    writer.write_window(audio, window.start_sample)
    session.metrics.add(
        audio, window.start_sample, session.state_checksum,
        active_friction=(_active_friction(window)
                         and not session.statistical_friction),
        energy=_window_energy(
            window, session.renderer, session._energy_cursor),
        delivery=audio)
    session.position = window.stop_sample
    session.event_count += _event_count(window)
    session.friction_chunk_count += len(getattr(window, "friction_chunks", ()))
    contacts, pushes = _contact_event_counts(window)
    session.contact_event_count += contacts
    session.push_onset_count += pushes


def _pressure(session, window):
    from sensetwin.sensors.audio.online_pbr import render_interval
    from sensetwin.sensors.audio.pbr_engine.render.statistical_session import (
        without_structural_friction,
    )
    if session.friction_mode == "bilateral_modal":
        return render_interval(session, window)
    observation = without_structural_friction(session, window.observation)
    count = window.stop_sample - window.start_sample
    if silent_leading_window(observation, session.modal_state):
        return session.render_silent_window(count)
    return session.render_window(
        observation, window.start_sample,
        pre_roll_samples=window.start_sample - window.pre_roll_start_sample,
        core_count=count)


def _add_friction_activity(session, window, audio) -> None:
    from sensetwin.sensors.audio.pbr_engine.render.statistical_session import (
        render_statistical)
    activity = render_statistical(session, window, audio)
    previous = session._activity_cursor
    session._activity_cursor = activity
    windows = activity[0] - previous[0]
    runs = activity[1] - previous[1]
    session.metrics.add_activity(windows, runs, audio if windows > 0 else None)


def _check_length(session, expected) -> None:
    if session.position > expected:
        raise ValueError("streaming render exceeded episode length")


def _flush_tail(session, writer, last, expected) -> None:
    remaining = expected - session.position
    if last is None or remaining <= 0:
        return
    tail = session.flush_tail(last.observation)[:, :remaining]
    writer.write_window(tail, session.position)
    session.metrics.add(
        tail, session.position, session.state_checksum, delivery=tail)
    session.position += tail.shape[1]
    if session.position != expected:
        raise ValueError("streaming render final sample count mismatch")


def _iter_applied(reader, manifest, sinks):
    from sensetwin.learning.visualization.observation_reader import (
        open_observation_artifact)
    from sensetwin.sensors.audio.automatic_contact_apply import (
        StreamingApplyTransformer)
    from .replay_intervals import applied_intervals
    window = _value(manifest, "window")
    with open_observation_artifact(
            _value(manifest, "observation_path"), **window) as observation:
        if not _value(manifest, "path"):
            yield from observation.iter_windows()
            return
        if hasattr(reader, "iter_batches"):
            batches = _replay_batches(reader, manifest, observation)
            yield from applied_intervals(reader, observation, sinks, batches)
            return
        transformer = StreamingApplyTransformer(observation, reader, *sinks)
        yield from transformer.iter_windows()


def _replay_batches(reader, manifest, observation):
    if not hasattr(reader, "replay_batches"):
        return reader.iter_batches()
    if isinstance(manifest, dict):
        return reader.replay_batches(
            manifest.get("n_samples", observation.n_samples),
            manifest.get("sample_rate", observation.sample_rate))
    return reader.replay_batches(manifest.n_samples, manifest.sample_rate)


def _sinks(manifest):
    from sensetwin.runtime.telemetry.records import Record
    from sensetwin.runtime.telemetry.spool import ChunkSpool
    from sensetwin.sensors.audio.pbr_engine.render.render_telemetry import (
        render_sinks)
    return render_sinks(manifest, _value, spool_factory=ChunkSpool,
                        record_factory=Record)


def _file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _value(manifest, name):
    if isinstance(manifest, dict):
        return manifest[name]
    return getattr(manifest, name)


def _metrics(manifest) -> dict:
    if isinstance(manifest, dict):
        return manifest.get("metrics", {})
    return getattr(manifest, "metrics", {})
