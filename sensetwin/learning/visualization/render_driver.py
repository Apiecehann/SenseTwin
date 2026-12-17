"""Bounded streaming render driver and provenance validation."""
from __future__ import annotations

import hashlib
import os
from dataclasses import replace
from pathlib import Path

from sensetwin.sensors.audio.pbr_engine.render.manifest import (
    RenderManifest, add_applied_metrics, build_manifest)
from sensetwin.sensors.audio.pbr_engine.render.session import (
    RenderSession)
from .render_driver_metrics import (
    active_friction as _active_friction, window_energy as _window_energy,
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
    from sensetwin.sensors.audio import pbr_engine
    path = os.environ.get("SENSETWIN_PBR_SDT_LIBRARY")
    if path is None:
        from scripts.build_native import library_path
        root = Path(__file__).resolve().parents[5]
        path = library_path(root / "build" / "native", "pbr_principled")
    return pbr_engine.PBRPhysicalRenderer(
        pbr_engine.PBRAcousticLibrary(), Path(path))


def run_streaming_render(apply_manifest, pcm_path, *, renderer=None
                         ) -> RenderManifest:
    """Consume bounded applied windows and atomically publish ordered PCM."""
    manifest = apply_manifest
    input_hash, apply_hash, reader = _open_render(manifest)
    session = RenderSession(
        _render_factory(renderer), pcm_path,
        sample_rate=_value(manifest, "sample_rate"),
        channels=_value(manifest, "channel_count"))
    session.statistical_friction = False
    session.friction_mode = ("bilateral_modal" if _value(manifest, "path")
                             else "statistical")
    session.contact_event_count = 0
    session.push_onset_count = 0
    with session.begin() as writer:
        last = _consume_windows(session, writer, manifest, reader)
        _check_length(session, _value(manifest, "n_samples"))
        _flush_tail(session, writer, last, _value(manifest, "n_samples"))
        session.checksum()
        writer.commit()
    result = build_manifest(
        session, input_hash, apply_hash, str(_value(manifest, "policy_hash")),
        str(_value(manifest, "code_hash")), session.event_count,
        session.friction_chunk_count)
    return add_applied_metrics(
        result, _metrics(manifest), getattr(last, "metrics", {}),
        session.contact_event_count, session.push_onset_count)


def finalize_observation_render(observation, pcm_path, *, renderer=None,
                                automatic=None, apply_manifest=None):
    """Render one duration-bounded observation with isolated telemetry."""
    if apply_manifest is not None:
        return _finalize_applied(
            observation, pcm_path, apply_manifest, renderer)
    context = _observation_context(observation)
    with context as opened:
        validate_observation_structure(opened.scene)
        if automatic is None:
            validate_first_window(opened)
        manifest = _finalization_manifest(opened, automatic)
        with _telemetry_context(manifest) as bounded:
            return run_streaming_render(
                bounded, pcm_path, renderer=renderer)


def _finalize_applied(observation, pcm_path, manifest, renderer):
    with _observation_context(observation) as opened:
        validate_observation_structure(opened.scene)
    return run_streaming_render(manifest, pcm_path, renderer=renderer)


def _open_render(manifest):
    from sensetwin.sensors.audio.automatic_contact_io import (
        open_automatic_contacts)
    input_hash, apply_hash = _hashes(manifest)
    reader = None
    if _value(manifest, "path"):
        reader = open_automatic_contacts(_value(manifest, "contacts_path"))
    return input_hash, apply_hash, reader


def _hashes(manifest):
    if not _value(manifest, "path"):
        return (_file_hash(Path(_value(manifest, "observation_path"))), "")
    input_hash = _file_hash(Path(_value(manifest, "contacts_path")))
    if input_hash != _value(manifest, "input_hash"):
        raise ValueError("automatic contact input hash mismatch")
    return input_hash, _file_hash(Path(_value(manifest, "path")))


def _consume_windows(session, writer, manifest, reader):
    last = None
    excited = False
    expected = int(_value(manifest, "n_samples"))
    for window in _bounded_windows(reader, manifest, expected):
        active = _validate_window_excitation(window.observation)
        excited = active or excited
        last = window
        _render_one(session, writer, window)
    if not excited:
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
    return replace(
        window, stop_sample=expected,
        tail_stop_sample=min(window.tail_stop_sample, expected))


def _render_one(session, writer, window) -> None:
    from sensetwin.sensors.audio.pbr_engine.render.statistical_session import (
        render_statistical, without_structural_friction,
    )
    if session.friction_mode == "bilateral_modal":
        _require_bilateral_evidence(session, window)
    observation = without_structural_friction(session, window.observation)
    count = window.stop_sample - window.start_sample
    if silent_leading_window(observation, session.modal_state):
        audio = session.render_silent_window(count)
    else:
        audio = session.render_window(
            observation, window.start_sample,
            pre_roll_samples=(window.start_sample
                              - window.pre_roll_start_sample),
            core_count=count)
    if session.statistical_friction:
        _add_friction_activity(session, window, audio)
    writer.write_window(audio, window.start_sample)
    session.metrics.add(
        audio, window.start_sample, session.state_checksum,
        active_friction=(_active_friction(window)
                         and not session.statistical_friction),
        energy=_window_energy(
            window, session.renderer, session._energy_cursor))
    session.position = window.stop_sample
    session.event_count += _event_count(window)
    session.friction_chunk_count += len(getattr(window, "friction_chunks", ()))
    contacts, pushes = _contact_event_counts(window)
    session.contact_event_count += contacts
    session.push_onset_count += pushes


def _contact_event_counts(window) -> tuple[int, int]:
    kinds = tuple(getattr(event, "payload", {}).get("kind")
                  for event in getattr(window, "events", ()))
    return kinds.count("impact"), kinds.count("push_onset")


def _add_friction_activity(session, window, audio) -> None:
    from sensetwin.sensors.audio.pbr_engine.render.statistical_session import (
        render_statistical)
    activity = render_statistical(session, window, audio)
    previous = session._activity_cursor
    session._activity_cursor = activity
    windows = activity[0] - previous[0]
    runs = activity[1] - previous[1]
    session.metrics.add_activity(windows, runs, audio if windows > 0 else None)


def _require_bilateral_evidence(session, window) -> None:
    chunks = getattr(window, "friction_chunks", ())
    power = _maximum_friction_power(chunks)
    if (power > 1.0e-12
            and not getattr(window.observation, "friction_sources", ())):
        raise ValueError(
            "bilateral modal friction lacks measured sources "
            f"for maximum chunk power {power!r}")
    batch = getattr(session.renderer, "native_batch", None)
    if hasattr(session.renderer, "native_batch") and not callable(
            getattr(batch, "run", None)):
        raise ValueError("bilateral modal friction requires native batch ABI")


def _maximum_friction_power(chunks) -> float:
    maximum = 0.0
    for chunk in chunks:
        maximum = max(maximum, _chunk_power(chunk))
    return maximum


def _chunk_power(chunk) -> float:
    return max((_row_power(row) for row in getattr(chunk, "rows", ())),
               default=0.0)


def _row_power(row) -> float:
    if isinstance(row, dict):
        return row.get("power_w", 0.0)
    return getattr(row, "power_w", 0.0)


def _check_length(session, expected) -> None:
    if session.position > expected:
        raise ValueError("streaming render exceeded episode length")


def _flush_tail(session, writer, last, expected) -> None:
    remaining = expected - session.position
    if last is None or remaining <= 0:
        return
    tail = session.flush_tail(last.observation)[:, :remaining]
    writer.write_window(tail, session.position)
    session.metrics.add(tail, session.position, session.state_checksum)
    session.position += tail.shape[1]
    if session.position != expected:
        raise ValueError("streaming render final sample count mismatch")


def _iter_applied(reader, manifest, sinks):
    from sensetwin.learning.visualization.observation_reader import (
        open_observation_artifact)
    if not _value(manifest, "path"):
        window = _value(manifest, "window")
        with open_observation_artifact(
                _value(manifest, "observation_path"), **window) as opened:
            yield from opened.iter_windows()
        return
    from sensetwin.sensors.audio.automatic_contact_apply import (
        StreamingApplyTransformer)
    from sensetwin.sensors.audio.automatic_contact_stream_apply import (
        windowed_contact_reader,
    )
    window = _value(manifest, "window")
    with open_observation_artifact(
            _value(manifest, "observation_path"), **window) as observation:
        reader = windowed_contact_reader(reader, observation)
        transformer = StreamingApplyTransformer(observation, reader, *sinks)
        yield from transformer.iter_windows()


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


def _event_count(window) -> int:
    first = window.pre_roll_start_sample
    events = getattr(window.observation, "events", ())
    return sum(window.start_sample <= first + round(event.time_s * 48000)
               < window.stop_sample for event in events)
