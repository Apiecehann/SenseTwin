"""Replay archived control intervals without borrowing future samples."""

from dataclasses import replace

from sensetwin.sensors.audio.online_pbr import (
    CausalMel, ContactIntervals, IntervalCounts, SR,
    feature_patches, render_interval,
)
from sensetwin.sensors.audio.pbr_engine.render.session import RenderSession

from .observation_reader import _window_observation, open_observation_artifact
from .render_validation import (
    validate_observation_structure, validate_window_excitation,
)


def _scene(reader, dt, start, stop):
    scene = _window_observation(reader, start, stop)
    # Array fields and events are half-open. Poses include the endpoint.
    final = reader.stream_frames(stop, stop + 1)
    objects = scene.group_object_frames + tuple(
        replace(row, time_s=(stop - start) / SR) for row in final)
    microphones = scene.microphone_frames
    initial = scene.group_objects
    if objects:
        objects = _endpoints(objects, dt, stop - start)
        initial = objects[0].objects
    if microphones:
        microphones = _endpoints(microphones, dt, stop - start)
    return replace(
        scene, group_objects=initial, group_object_frames=objects,
        microphone_frames=microphones, duration_s=dt)


def _endpoints(frames, dt, count):
    if tuple(round(row.time_s * SR) for row in frames) != (0, count):
        raise ValueError("missing or misaligned control interval poses")
    return frames[0], replace(frames[1], time_s=dt)


def _check_scene(reader, observation):
    from sensetwin.sensors.audio.automatic_contact_provenance import (
        file_sha256,
    )

    digest = reader.manifest.get("source_observation_hash")
    if digest is not None and file_sha256(observation.path) != digest:
        raise ValueError("automatic contacts belong to another observation")


def applied_intervals(reader, observation, sinks):
    """Apply each measured control interval once, in archive order."""
    from functools import partial

    _check_scene(reader, observation)
    clock = ContactIntervals(reader, *sinks)
    scene = partial(_scene, observation)
    for batch in reader.iter_batches():
        yield clock.apply(batch, scene)
    if clock.start != observation.n_samples:
        raise ValueError("incomplete replay interval coverage")


def replay_features(observation, contacts, shapes, *, renderer=None):
    """Yield pre-encoding pressure and causal patches in microphone order."""
    from sensetwin.sensors.audio.automatic_contact_io import (
        open_automatic_contacts,
    )
    from .render_driver import _render_factory

    reader = open_automatic_contacts(contacts)
    with open_observation_artifact(observation) as opened:
        validate_observation_structure(opened.scene)
        reader.validate_for_replay(opened.n_samples, SR)
        session = RenderSession(
            _render_factory(renderer), ".", channels=opened.channel_count)
        features = tuple(CausalMel(*shape) for shape in shapes)
        sink = IntervalCounts()
        for window in applied_intervals(reader, opened, (sink, sink)):
            validate_window_excitation(window.observation)
            pressure = render_interval(session, window)
            session.position = window.stop_sample
            yield pressure.copy(), feature_patches(features, pressure)
