"""Isolate the mutable contact and microphone state of one live step."""

from copy import copy
from dataclasses import replace

from .automatic_contact_derive_cache import DerivationCache


def trial_step(live, counts):
    trial = copy(live)
    trial.intervals = copy(live.intervals)
    trial.intervals.transformer = _transformer(
        live.intervals.transformer, counts)
    trial.session = live.session.trial_core()
    # Acquisition replaces its channel tuple only after a complete block.
    trial.acquisition = copy(live.acquisition)
    trial.features = tuple(copy(mel) for mel in live.features)
    return trial


def _transformer(source, sink):
    trial = copy(source)
    trial.event_sink = trial.friction_sink = sink
    trial.metrics = source.metrics.copy()
    trial._activity_state = source._activity_state.copy()
    trial._points = copy(source._points)
    trial._pending_records = source._pending_records.copy()
    trial._derivation_cache = DerivationCache()
    trial.tracks = _pairs(source.tracks)
    if source.detector is not None:
        trial.detector = _detector(source.detector)
    return trial


def _pairs(states):
    # State transitions replace references to immutable measured rows.
    return {key: copy(state) for key, state in states.items()}


def _detector(detector):
    trial = copy(detector)
    trial.states = _pairs(detector.states)
    trial._recent = detector._recent.copy()
    counts = detector.diagnostics.rejection_counts.copy()
    trial.diagnostics = replace(detector.diagnostics, rejection_counts=counts)
    return trial


def _published(sensors):
    outputs = [sensor._data for sensor in sensors if hasattr(sensor, "_data")]
    return [(data, data.mel_patch) for data in outputs]


def publish_patches(sensors, patches):
    """AudioSensor swaps its patch reference on publication."""
    previous = _published(sensors)
    try:
        for sensor, patch in zip(sensors, patches, strict=True):
            sensor.publish_pressure_features(patch)
    except Exception:
        _restore(previous)
        raise


def _restore(previous):
    for data, patch in previous:
        data.mel_patch = patch


def accept_step(live, trial, counts):
    live.session.accept_core(trial.session)
    trial.session = live.session
    trial.events, trial.chunks = counts.events, counts.chunks
    transformer = trial.intervals.transformer
    transformer.event_sink = transformer.friction_sink = live
    vars(live).update(vars(trial))
