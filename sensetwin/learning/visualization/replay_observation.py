"""Persist and restore compact, pickle-free causal audio observations."""
from __future__ import annotations

from dataclasses import fields, is_dataclass, replace

import numpy as np

from .artifact_types import restore_object
from ...sensors.audio.microphone_models import MicrophoneModel
from ...sensors.audio.pbr_engine.core.acoustic_frame import AcousticFrame
from ...sensors.audio.pbr_engine.core.contact_record import (
    ContactRecord, LoadInterval)
from ...sensors.audio.pbr_engine.core.friction_source import (
    ContinuousFrictionSource)
from ...sensors.audio.pbr_engine.core.microphone import (
    MicrophoneFrame, MicrophonePose, MicrophoneSpec)
from ...sensors.audio.pbr_engine.core.observation import (
    CausalSceneObservation, DiscreteStrikeEvent, RobotSourceSlot)
from ...sensors.audio.pbr_engine.physics.graph.contact_profile import (
    ContactProfile)
from ...sensors.audio.pbr_engine.physics.graph.drive_profile import (
    DriveProfile)
from ...sensors.audio.pbr_engine.physics.graph.layer_profile import (
    LayerProfile)
from ...sensors.audio.pbr_engine.physics.graph.plate_profile import (
    PlateProfile)
from ...sensors.audio.pbr_engine.physics.graph.spec import (
    AssemblySpec, ElementSpec, JunctionSpec, PortSpec)
from ...sensors.audio.pbr_engine.physics.group.external import (
    ExternalSupportRecord)
from ...sensors.audio.pbr_engine.physics.group.frames import GroupObjectFrame
from ...sensors.audio.pbr_engine.physics.group.model import (
    BoundaryLoad, GroupObject, ObjectPose)
from ...sensors.audio.pbr_engine.physics.group.statics import (
    AppliedLoad, StaticSolution)

FORMAT = "sensetwin.replay_audio_observation"
VERSION = 5
SAMPLE_RATE = 48000
STREAM_BLOCK_SAMPLES = SAMPLE_RATE
_TYPES = {cls.__name__: cls for cls in (
    CausalSceneObservation, DiscreteStrikeEvent, RobotSourceSlot,
    ContactRecord, LoadInterval, ContinuousFrictionSource, AcousticFrame,
    MicrophoneModel, MicrophoneSpec, MicrophonePose, MicrophoneFrame,
    AssemblySpec,
    ElementSpec, PortSpec, JunctionSpec, ContactProfile, DriveProfile,
    LayerProfile, PlateProfile, GroupObject, ObjectPose, GroupObjectFrame,
    BoundaryLoad, ExternalSupportRecord, AppliedLoad, StaticSolution,
)}


def _json_default(value, arrays):
    if isinstance(value, np.ndarray):
        return _array_reference(value, arrays)
    if is_dataclass(value):
        return _dataclass_record(value)
    return _scalar_default(value)


def _scalar_default(value):
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"cannot serialize {type(value).__name__}")


def _array_reference(value, arrays):
    name = (arrays.next_name() if hasattr(arrays, "next_name")
            else f"array_{len(arrays)}")
    arrays[name] = value
    return {"__array__": name, "__shape__": value.shape,
            "__dtype__": np.lib.format.dtype_to_descr(value.dtype)}


def _dataclass_record(value):
    return {"__type__": type(value).__name__, "fields": {
        field.name: getattr(value, field.name) for field in fields(value)}}


def save_observation_artifact(observation, path, *, world=0,
                               stream_records, audio_blocks):
    """Write v5 from explicit single-pass stream and audio-block inputs."""
    from .observation_writer import save_observation_artifact as save

    return save(observation, path, world=world, stream_records=stream_records,
                audio_blocks=audio_blocks)


def _stream_records(observation):
    groups = (("droplet", observation.droplet_events),
              ("event", observation.events),
              ("frame", observation.group_object_frames),
              ("microphone", observation.microphone_frames))
    for name, values in groups:
        for value in values:
            yield name, value


def _stream_time(value):
    if hasattr(value, "time_s"):
        return value.time_s
    return _encoded_stream_time(value)


def _encoded_stream_time(value):
    fields = value.get("fields", value) if isinstance(value, dict) else value
    return fields["time_s"] if "time_s" in fields else fields[0]


def _freeze(value):
    if isinstance(value, np.ndarray):
        return value.shape, value.tobytes()
    if is_dataclass(value):
        return type(value).__name__, tuple(
            (field.name, _freeze(getattr(value, field.name)))
            for field in fields(value))
    return _freeze_collection(value)


def _freeze_collection(value):
    if isinstance(value, (list, tuple)):
        return tuple(_freeze(item) for item in value)
    if isinstance(value, dict):
        return tuple(sorted((key, _freeze(item))
                            for key, item in value.items()))
    return _freeze_set(value)


def _freeze_set(value):
    if isinstance(value, set):
        return frozenset(_freeze(item) for item in value)
    return value


def _restore_observation(record, arrays):
    compact = _compact_rows(record)
    if compact is not None:
        record = {**record, "group_object_frames": ()}
    observation = restore_object(
        record, CausalSceneObservation, arrays, _TYPES)
    if compact is not None:
        frames = _restore_compact_frames(
            compact, observation.group_objects, arrays)
        observation = replace(observation, group_object_frames=frames)
    return observation


def _compact_rows(record):
    value = record.get("group_object_frames")
    if isinstance(value, dict):
        return value.get("__compact_frames__")
    return None


def _restore_compact_frames(rows, objects, arrays):
    cache = {}
    return tuple(GroupObjectFrame(row["time_s"], tuple(
        _compact_member(item, objects, cache, arrays)
        for item in row["objects"])) for row in rows)


def _compact_member(item, objects, cache, arrays):
    index = item["__member__"]
    if type(index) is not int or not 0 <= index < len(objects):
        raise ValueError("invalid compact audio observation member")
    pose = restore_object(item["pose"], ObjectPose, arrays, _TYPES)
    return _cached_member(index, pose, objects, cache)


def _cached_member(index, pose, objects, cache):
    key = index, pose
    try:
        hash(key)
    except TypeError:
        return replace(objects[index], pose=pose)
    if key not in cache:
        cache[key] = replace(objects[index], pose=pose)
    return cache[key]


def _validate_duration(observation):
    if not isinstance(observation, CausalSceneObservation):
        raise ValueError("audio observation must be CausalSceneObservation")
    expected = round(observation.duration_s * SAMPLE_RATE)
    if expected <= 0 or observation.n_samples != expected:
        raise ValueError(
            "audio observation n_samples must match duration at 48k")
