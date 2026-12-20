"""Replay archived control intervals without borrowing future samples."""

from dataclasses import replace
from functools import partial

from sensetwin.sensors.audio.online_pbr import (
    ContactIntervals, FeatureIntervals, SR,
)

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
    objects = _endpoints(objects, dt, stop - start)
    microphones = _endpoints(scene.microphone_frames, dt, stop - start)
    return replace(
        scene, group_objects=objects[0].objects, group_object_frames=objects,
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
    if not digest:
        raise ValueError("missing source observation hash")
    if file_sha256(observation.path) != digest:
        raise ValueError("automatic contacts belong to another observation")


def applied_intervals(reader, observation, sinks, batches=None):
    """Apply each measured control interval once, in archive order."""
    _check_scene(reader, observation)
    clock = ContactIntervals(reader, *sinks)
    scene = partial(_scene, observation)
    if batches is None:
        batches = reader.iter_batches()
    for batch in batches:
        yield clock.apply(batch, scene)
    _require_complete(clock, observation)


def _require_complete(clock, observation):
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
        _check_scene(reader, opened)
        models = tuple(spec.model for spec in opened.scene.microphones)
        clock = FeatureIntervals(
            reader, shapes, _render_factory(renderer),
            models=models, seed=opened.scene.microphone_seed)
        if len(clock.features) != opened.channel_count:
            raise ValueError("inconsistent replay feature count")
        scene = partial(_scene, opened)
        for batch in reader.iter_batches():
            yield clock.process(batch, scene, validate_window_excitation)
        _require_complete(clock.intervals, opened)
