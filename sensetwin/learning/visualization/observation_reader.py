"""Lazy observation access with fixed scene and bounded array windows."""
from __future__ import annotations

from contextlib import ExitStack
from copy import copy
from dataclasses import fields, replace
import json
import math
from zipfile import ZipFile

import numpy as np

from .observation_stream import OrderedStreamReader, StoredAudioField
from .replay_observation import FORMAT, VERSION, _restore_observation


class _LazyArrays:
    def __init__(self, payload) -> None:
        self.payload = payload

    def __getitem__(self, name):
        return self.payload[name]


class ObservationReader:
    """Own one compressed artifact and materialize only requested samples."""

    def __init__(self, path, *, core_s: float = 1.0,
                 pre_roll_s: float = 2.0, tail_s: float = 4.0) -> None:
        _validate_window_duration(core_s, pre_roll_s, tail_s)
        self.path = path
        self.core_s = float(core_s)
        self.pre_roll_s = float(pre_roll_s)
        self.tail_s = float(tail_s)
        self._read_ranges = {}
        with ExitStack() as stack:
            self._archive = stack.enter_context(ZipFile(path))
            self._load_scene(stack)
            self._resources = stack.pop_all()

    def _load_scene(self, stack):
        manifest = _read_manifest(self._archive)
        self.world = int(manifest.get("world", 0))
        encoded = manifest.get("observation", {})
        record = encoded.get("fields", encoded)
        source = stack.enter_context(self._archive.open("arrays.npz"))
        arrays = _LazyArrays(stack.enter_context(
            np.load(source, allow_pickle=False)))
        self._record = record
        self._arrays = arrays

        def open_records():
            return stack.enter_context(self._archive.open("streams.jsonl"))

        self._stream = OrderedStreamReader(open_records, arrays)
        fixed = {key: value for key, value in record.items()
                 if not _stream_field(key)}
        self.scene = _restore_observation(fixed, arrays)
        self.sample_rate = 48000
        self.n_samples = int(self.scene.n_samples)
        self.channel_count = max(1, len(self.scene.microphones))
        if round(self.scene.duration_s * self.sample_rate) != self.n_samples:
            raise ValueError("audio observation duration mismatch")

    def iter_windows(self):
        """Yield fixed-size, optionally overlapping observation windows."""
        core = max(1, round(self.core_s * self.sample_rate))
        pre = max(0, round(self.pre_roll_s * self.sample_rate))
        tail = max(0, round(self.tail_s * self.sample_rate))
        for start in range(0, self.n_samples, core):
            stop = min(self.n_samples, start + core)
            first, last = max(0, start - pre), min(
                self.n_samples, stop + tail)
            yield _Window(self, start, stop, first, last)

    def close(self) -> None:
        self._resources.close()

    def stream_window(self, name, first, last):
        return _stream_window(self, name, first, last)

    def stream_events(self, first, last):
        return _events(self._stream.events(first, last), first, last)

    def stream_droplets(self, first, last):
        return _droplets(self._stream.droplets(first, last), first, last)

    def stream_frames(self, first, last):
        return self._stream.frames(first, last)

    def stream_microphone_frames(self, first, last):
        return _microphone_frames(
            self._stream.microphone_frames(first, last), first)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


class _Window:
    def __init__(self, reader, start, stop, first, last) -> None:
        self.reader = reader
        self.start_sample = start
        self.stop_sample = stop
        self.pre_roll_start_sample = first
        self.tail_stop_sample = last
        self.sample_rate = reader.sample_rate
        self.observation = _window_observation(reader, first, last)


def open_observation_artifact(path, **kwargs) -> ObservationReader:
    return ObservationReader(path, **kwargs)


def _read_manifest(archive):
    manifest = json.loads(archive.read("manifest.json"))
    identity = manifest.get("format"), manifest.get("version")
    if identity != (FORMAT, VERSION):
        raise ValueError("unsupported replay-audio observation format")
    _validate_manifest_record(manifest)
    return manifest


def _validate_manifest_record(manifest):
    record = manifest.get("observation", {})
    record = record.get("fields", record)
    required = {"mechanism_kind", "duration_s", "n_samples", "seed"}
    missing = required - set(record)
    if missing:
        raise ValueError("audio observation missing required field(s): "
                         f"{sorted(missing)}")
    _validate_microphones(record)
    if "microphone_frames" in record:
        raise ValueError(
            "audio observation microphone_frames must use the stream")


def _validate_microphones(record):
    seed = record.get("microphone_seed")
    if type(seed) is not int or seed < 0:
        raise ValueError("missing or invalid microphone noise seed")
    if not all(map(_has_model, record.get("microphones", ()))):
        raise ValueError("missing archived microphone model")


def _has_model(spec):
    return isinstance(spec, dict) and "model" in spec.get("fields", {})


def _stream_window(reader, name, first, last):
    value = reader._record.get(name)
    if value is None:
        return np.zeros(0)
    reference = _array_reference_name(value, name)
    if value.get("__shape__", (1,))[-1] == 0:
        return _empty_audio_window(value)
    _validate_read_range(reader, name, first, last)
    field = StoredAudioField(reader._archive, f"streams/{reference}.npy",
                             value, reader.n_samples)
    return field.read(reader._archive, first, last)


def _validate_window_duration(core_s, pre_roll_s, tail_s) -> None:
    values = (float(core_s), float(pre_roll_s), float(tail_s))
    if not all(math.isfinite(value) and value >= 0 for value in values):
        raise ValueError(
            "audio window durations must be finite and nonnegative")
    if sum(values) > 8.0:
        raise ValueError("audio window core + pre-roll + tail exceeds 8s")


def _empty_audio_window(value):
    return np.empty(value["__shape__"], dtype=value["__dtype__"])


def _validate_read_range(reader, name, first, last) -> None:
    _validate_read_bounds(reader, name, first, last)
    previous = reader._read_ranges.get(name)
    if previous is not None and not _overlaps_previous(
            first, last, previous):
        raise ValueError("audio reads must be monotonic and overlap")
    reader._read_ranges[name] = (first, last)


def _validate_read_bounds(reader, name, first, last) -> None:
    if not 0 <= first <= last <= reader.n_samples:
        raise ValueError(f"audio read for {name} is outside the observation")
    if last - first > 8 * reader.sample_rate:
        raise ValueError(f"audio read for {name} exceeds the 8s limit")


def _overlaps_previous(first, last, previous) -> bool:
    after_start = first >= previous[0]
    after_stop = last >= previous[1]
    return after_start and after_stop and first <= previous[1]


def _array_reference_name(value, name):
    reference = value.get("__array__") if isinstance(value, dict) else None
    if reference is None:
        raise ValueError(f"stream field {name} is not a stored array")
    return reference


def _window_observation(reader, first: int, last: int):
    scene = reader.scene
    window = copy(scene)
    for item in fields(scene):
        value = getattr(scene, item.name)
        if item.name.endswith("_48k"):
            setattr(window, item.name,
                    reader.stream_window(item.name, first, last))
    window.n_samples = last - first
    window.duration_s = window.n_samples / 48000.0
    window.events = reader.stream_events(first, last)
    window.droplet_events = reader.stream_droplets(first, last)
    window.group_object_frames = _local_frames(
        reader.stream_frames(first, last), first)
    window.microphone_frames = reader.stream_microphone_frames(first, last)
    return window


def _events(events, first, last):
    selected = []
    for original in events:
        at = round(original.time_s * 48000)
        if not first <= at < last:
            continue
        event = copy(original)
        event.time_s = (at - first) / 48000.0
        selected.append(event)
    return selected


def _droplets(droplets, first, last):
    selected = []
    for original in droplets:
        at = round(original[0] * 48000)
        if not first <= at < last:
            continue
        selected.append(((at - first) / 48000.0, *original[1:]))
    return selected


def _local_frames(frames, first):
    return tuple(replace(frame, time_s=(
        round(frame.time_s * 48000) - first) / 48000.0)
        for frame in frames)


def _microphone_frames(frames, first):
    values = tuple(frames)
    shifted = [replace(original, time_s=(
        max(0, round(original.time_s * 48000) - first) / 48000.0))
        for original in values]
    if shifted and round(values[0].time_s * 48000) < first:
        if len(shifted) > 1 and shifted[1].time_s == 0.0:
            shifted = shifted[1:]
        else:
            shifted[0] = _start_frame(values[0], values[1], first)
    return tuple(shifted)


def _start_frame(previous, following, first):
    target = first / 48000.0
    span = following.time_s - previous.time_s
    fraction = (target - previous.time_s) / span
    poses = tuple(_pose_at(left, right, fraction)
                  for left, right in zip(previous.poses, following.poses))
    return replace(previous, time_s=0.0, poses=poses)


def _pose_at(previous, following, fraction):
    position = tuple(
        (1.0 - fraction) * left + fraction * right
        for left, right in zip(previous.position, following.position))
    return replace(previous, position=position,
                   quaternion_xyzw=_quaternion_at(
                       previous.quaternion_xyzw,
                       following.quaternion_xyzw, fraction))


def _quaternion_at(previous, following, fraction):
    left = np.asarray(previous, dtype=float)
    right = np.asarray(following, dtype=float)
    if float(np.dot(left, right)) < 0.0:
        right = -right
    value = (1.0 - fraction) * left + fraction * right
    return tuple(value / np.linalg.norm(value))


def _stream_field(name):
    return name.endswith("_48k") or name in (
        "events", "droplet_events", "group_object_frames",
        "microphone_frames")
