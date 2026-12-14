"""Persist and restore compact, pickle-free causal audio observations."""
from __future__ import annotations

from dataclasses import fields, is_dataclass, replace
from io import BytesIO
import json
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

from .artifact_types import restore_object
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
VERSION = 2
SAMPLE_RATE = 48000
_TYPES = {cls.__name__: cls for cls in (
    CausalSceneObservation, DiscreteStrikeEvent, RobotSourceSlot,
    ContactRecord, LoadInterval, ContinuousFrictionSource, AcousticFrame,
    MicrophoneSpec, MicrophonePose, MicrophoneFrame, AssemblySpec,
    ElementSpec, PortSpec, JunctionSpec, ContactProfile, DriveProfile,
    LayerProfile, PlateProfile, GroupObject, ObjectPose, GroupObjectFrame,
    BoundaryLoad, ExternalSupportRecord, AppliedLoad, StaticSolution,
)}


def _json_default(value, arrays):
    if isinstance(value, np.ndarray):
        name = f"array_{len(arrays)}"
        arrays[name] = value
        return {"__array__": name}
    if is_dataclass(value):
        return {"__type__": type(value).__name__, "fields": {
            field.name: getattr(value, field.name)
            for field in fields(value)}}
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"cannot serialize {type(value).__name__}")


def save_observation_artifact(observation, path, *, world=0):
    arrays = {}
    record = _json_default(observation, arrays)
    _compact_frame_records(record, observation, arrays)
    payload = {"format": FORMAT, "version": VERSION, "world": int(world),
               "observation": record}
    text = json.dumps(payload, default=lambda value: _json_default(
        value, arrays))
    buffer = BytesIO()
    np.savez_compressed(buffer, **arrays)
    with ZipFile(path, "w", ZIP_DEFLATED) as archive:
        archive.writestr("manifest.json", text)
        archive.writestr("arrays.npz", buffer.getvalue())


def _compact_frame_records(record, observation, arrays):
    encoded = record.get("fields", {})
    bases = tuple(observation.group_objects)
    if not observation.group_object_frames or not bases:
        return
    indices = {_member_key(member): index
               for index, member in enumerate(bases)}
    compact = [_compact_frame(source, indices, arrays)
               for source in observation.group_object_frames]
    if all(frame is not None for frame in compact):
        encoded["group_object_frames"] = {"__compact_frames__": compact}


def _compact_frame(source, indices, arrays):
    rows = []
    for member in source.objects:
        index = indices.get(_member_key(member))
        if index is None:
            return None
        rows.append({"__member__": index,
                     "pose": _json_default(member.pose, arrays)})
    return {"time_s": source.time_s, "objects": rows}


def _freeze(value):
    if isinstance(value, np.ndarray):
        return value.shape, value.tobytes()
    if isinstance(value, (list, tuple)):
        return tuple(_freeze(item) for item in value)
    if isinstance(value, dict):
        return tuple(sorted((key, _freeze(item))
                            for key, item in value.items()))
    if isinstance(value, set):
        return frozenset(_freeze(item) for item in value)
    if is_dataclass(value):
        return type(value).__name__, tuple(
            (field.name, _freeze(getattr(value, field.name)))
            for field in fields(value))
    return value


def _member_key(member):
    return (member.id, _freeze(member.spec), member.mass_kg,
            _freeze(member.center_m), member.is_static)


def load_observation_artifact(path):
    with ZipFile(path) as archive:
        manifest = json.loads(archive.read("manifest.json"))
        stated = manifest.get("format"), manifest.get("version")
        if stated[0] != FORMAT or stated[1] not in (1, VERSION):
            raise ValueError("unsupported replay-audio observation format")
        with np.load(BytesIO(archive.read("arrays.npz")),
                     allow_pickle=False) as payload:
            arrays = {name: payload[name] for name in payload.files}
    encoded = manifest.get("observation", {})
    record = encoded.get("fields", encoded)
    required = {"mechanism_kind", "duration_s", "n_samples", "seed"}
    missing = required - set(record)
    if missing:
        raise ValueError("audio observation missing required field(s): "
                         f"{sorted(missing)}")
    observation = _restore_observation(record, arrays)
    _validate_duration(observation)
    return observation, int(manifest.get("world", 0))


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
    key = index, pose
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
