"""Render recorded PBR audio without constructing or stepping a simulator.

A run's ``audio_observation.npz`` holds one pickle-free causal observation.
Scalar force diagnostics cannot recover its geometry or contact identities.
Optional automatic-contact evidence is applied before spatial rendering.
"""

from __future__ import annotations

import argparse
from dataclasses import fields, is_dataclass
from io import BytesIO
import json
import os
from pathlib import Path
import sys
from typing import Mapping, Sequence
import wave
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import yaml

from ..recording.reader import recording_path, read_recording
from ..recording.schema import ROLE_SCENE, RecordingError, scene_path
from .artifact_types import restore_object
from ...sensors.audio.automatic_contact_apply import apply_automatic_contacts
from ...sensors.audio.automatic_contact_io import load_automatic_contacts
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

FORMAT, VERSION = "sensetwin.replay_audio_observation", 1
SAMPLE_RATE, EXIT_USAGE = 48000, 3
ROOT = Path(__file__).resolve().parents[3]

_TYPES = {cls.__name__: cls for cls in (
    CausalSceneObservation, DiscreteStrikeEvent, RobotSourceSlot,
    ContactRecord, LoadInterval, ContinuousFrictionSource, AcousticFrame,
    MicrophoneSpec, MicrophonePose, MicrophoneFrame, AssemblySpec,
    ElementSpec, PortSpec, JunctionSpec, ContactProfile, DriveProfile,
    LayerProfile, PlateProfile, GroupObject, ObjectPose, GroupObjectFrame,
    BoundaryLoad, ExternalSupportRecord, AppliedLoad, StaticSolution,
)}
def _array_record(value, arrays):
    name = f"array_{len(arrays)}"
    arrays[name] = value
    return {"__array__": name}

def _scalar_record(value):
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"cannot serialize {type(value).__name__}")

def _json_default(value, arrays):
    if isinstance(value, np.ndarray):
        return _array_record(value, arrays)
    if is_dataclass(value):
        return {"__type__": type(value).__name__, "fields": {
            field.name: getattr(value, field.name)
            for field in fields(value)}}
    return _scalar_record(value)
def save_observation_artifact(observation, path, *, world=0):
    arrays = {}
    payload = {"format": FORMAT, "version": VERSION, "world": int(world),
               "observation": observation}
    text = json.dumps(payload, default=lambda value:
                      _json_default(value, arrays))
    buffer = BytesIO()
    np.savez_compressed(buffer, **arrays)
    with ZipFile(path, "w", ZIP_DEFLATED) as archive:
        archive.writestr("manifest.json", text)
        archive.writestr("arrays.npz", buffer.getvalue())
def _record_type(value):
    cls = _TYPES.get(value.get("__type__"))
    if cls is None and "__type__" in value:
        raise ValueError(f"unsupported audio record {value['__type__']!r}")
    return cls

def _object_hook(value, arrays):
    if "__array__" in value:
        return arrays[value["__array__"]]
    cls = _record_type(value)
    if cls is None:
        return value
    return restore_object(value["fields"], cls, arrays)
def load_observation_artifact(path):
    with ZipFile(path) as archive:
        manifest = json.loads(archive.read("manifest.json"))
        stated = manifest.get("format"), manifest.get("version")
        if stated != (FORMAT, VERSION):
            raise ValueError("unsupported replay-audio observation format")
        with np.load(BytesIO(archive.read("arrays.npz")),
                     allow_pickle=False) as payload:
            arrays = {name: payload[name] for name in payload.files}
    encoded = manifest.get("observation", {})
    record = encoded.get("fields", encoded)
    required = {"mechanism_kind", "duration_s", "n_samples", "seed"}
    missing = required - set(record)
    if missing:
        raise ValueError(f"audio observation missing required field(s): "
                         f"{sorted(missing)}")
    observation = restore_object(record, CausalSceneObservation, arrays, _TYPES)
    _validate_duration(observation)
    return observation, int(manifest.get("world", 0))
def _validate_duration(observation):
    if not isinstance(observation, CausalSceneObservation):
        raise ValueError("audio observation must be CausalSceneObservation")
    expected = round(observation.duration_s * SAMPLE_RATE)
    if expected <= 0 or observation.n_samples != expected:
        raise ValueError(
            "audio observation n_samples must match duration at 48k")
def _validate_excitation(observation):
    if not observation.microphones:
        raise ValueError(
            "audio observation missing required field: microphones")
    names = tuple(field.name for field in fields(CausalSceneObservation)
                  if field.name.endswith("_48k"))
    finite = all(np.isfinite(getattr(observation, name)).all()
                 for name in names)
    if not finite or not (observation.events or observation.friction_sources
                          or any(np.any(getattr(observation, name))
                                 for name in names)):
        raise ValueError("audio observation has no finite excitation input")
def _recording_inputs(recording):
    forces = tuple(c for c in recording.schema.channels
                   if c.name.startswith("force."))
    bodies = tuple(c.name for c in recording.schema.channels
                   if c.role == ROLE_SCENE)
    microphones = tuple(name for name in recording.schema.sensors
                        if name.startswith("audio:"))
    paths = tuple(c.path for c in forces) + tuple(map(scene_path, bodies))
    paths += tuple(f"sensors/{name}/pose" for name in microphones)
    for name in paths:
        if name in recording.channels and not np.isfinite(
                recording.channels[name]).all():
            raise ValueError(f"recorded channel {name} is non-finite")
    return {"force_channels": sorted(c.name for c in forces),
            "body_pose_count": len(bodies),
            "recorded_microphones": list(microphones)}
def _automatic_path(args, run_dir):
    if args.automatic_contacts:
        return Path(args.automatic_contacts)
    candidate = run_dir / "automatic_contacts.npz"
    use = not args.no_automatic_contacts and candidate.is_file()
    return candidate if use else None
def _renderer(path):
    from sensetwin.sensors.audio.pbr_engine import (
        PBRAcousticLibrary, PBRPhysicalRenderer,
    )
    return PBRPhysicalRenderer(PBRAcousticLibrary(), Path(path))
def _native_path(explicit):
    if explicit or os.environ.get("SENSETWIN_PBR_SDT_LIBRARY"):
        return explicit or os.environ["SENSETWIN_PBR_SDT_LIBRARY"]
    from scripts.build_native import library_path
    return library_path(ROOT / "build" / "native", "pbr_principled")
def _pcm(audio):
    values = np.asarray(audio, dtype=np.float32)
    if values.ndim != 2 or values.shape[0] != 2:
        raise ValueError("PBR renderer must return stereo [2, samples]")
    if not np.isfinite(values).all():
        raise ValueError("PBR renderer returned non-finite samples")
    return np.clip(values.T, -1.0, 1.0)
def _write_wav(path, audio):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm = (np.rint(_pcm(audio) * 32767.0)).astype("<i2")
    with wave.open(str(path), "wb") as output:
        output.setparams((2, 2, SAMPLE_RATE, 0, "NONE", "not compressed"))
        output.writeframes(pcm.tobytes())
    return float(np.max(np.abs(pcm.astype(np.float32))) / 32768.0)
def _recording_duration(recording):
    if recording.rows <= 0 or not np.isfinite(recording.fps):
        raise ValueError("recording must contain rows and a finite frame rate")
    return recording.rows / float(recording.fps)

def _render_observation(observation, out, *, renderer, automatic, world,
                        duration):
    diagnostics = {}
    if automatic is not None:
        observation, diagnostics = apply_automatic_contacts(
            observation, automatic, world=world)
    _validate_excitation(observation)
    audio, render_meta = renderer.render_spatial_48k(observation)
    peak = _write_wav(out, audio)
    return {"sample_rate": SAMPLE_RATE, "channels": 2,
            "duration": duration, "peak": peak,
            "events": len(observation.events),
            "friction_sources": len(observation.friction_sources),
            "automatic_contacts": diagnostics,
            "render_metadata": render_meta}

def render_replay_audio(recording, observation, out, *, renderer,
                        automatic=None, world=0):
    duration = _recording_duration(recording)
    if abs(observation.duration_s - duration) > 1.0 / SAMPLE_RATE:
        raise ValueError(f"audio observation duration {observation.duration_s} "
                         f"does not match recording duration {duration}")
    return _render_observation(
        observation, out, renderer=renderer, automatic=automatic,
        world=world, duration=duration)

def render_observation_file(observation_path, out, *, automatic_path=None,
                            sdt_library=None, world=0):
    """Render a saved same-run observation without reading an RRD."""
    artifact = Path(observation_path)
    if not artifact.is_file():
        raise FileNotFoundError(f"missing audio observation: {artifact}")
    observation, recorded_world = load_observation_artifact(artifact)
    automatic = (load_automatic_contacts(automatic_path)
                 if automatic_path else None)
    selected_world = _selected_world(world, recorded_world)
    metadata = _render_observation(
        observation, out, renderer=_renderer(_native_path(sdt_library)),
        automatic=automatic, world=selected_world,
        duration=observation.duration_s)
    metadata.update({
        "out": str(out), "world": selected_world,
        "observation_file": str(artifact),
        "automatic_contacts_file": str(automatic_path or ""),
    })
    return metadata
def parse_args(argv: Sequence[str] | None = None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("recording", "task-config", "out"):
        parser.add_argument(f"--{name}", required=True)
    for name in ("observation", "automatic-contacts", "sdt-library"):
        parser.add_argument(f"--{name}")
    parser.add_argument("--world", type=int)
    parser.add_argument("--no-automatic-contacts", action="store_true")
    return parser.parse_args(argv)
def _read_config(path):
    config = Path(path)
    valid = config.is_file() and isinstance(yaml.safe_load(
        config.read_text(encoding="utf-8")), Mapping)
    if not valid:
        raise ValueError(f"invalid task config: {config}")

def _artifact_path(explicit, run_dir):
    path = Path(explicit) if explicit else run_dir / "audio_observation.npz"
    if not path.is_file():
        raise FileNotFoundError(f"missing audio observation: {path}; "
                                "record a causal PBR observation")
    return path

def _selected_world(requested, recorded):
    return recorded if requested is None else requested

def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        _read_config(args.task_config)
        recording = read_recording(recording_path(args.recording))
        inputs = _recording_inputs(recording)
        run_dir = recording.path.parent
        artifact = _artifact_path(args.observation, run_dir)
        observation, recorded_world = load_observation_artifact(artifact)
        automatic_path = _automatic_path(args, run_dir)
        automatic = (load_automatic_contacts(automatic_path)
                     if automatic_path else None)
        world = _selected_world(args.world, recorded_world)
        metadata = render_replay_audio(
            recording, observation, args.out, renderer=_renderer(
                _native_path(args.sdt_library)), automatic=automatic,
            world=world)
    except (OSError, ValueError, RecordingError) as exc:
        print(f"[replay-audio] {exc}", file=sys.stderr)
        return EXIT_USAGE
    metadata.update(inputs)
    metadata.update({"out": str(args.out), "world": world,
                     "automatic_contacts_file": str(automatic_path or "")})
    print(json.dumps(metadata, sort_keys=True))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
