"""Bounded, atomic PBR replay from recorded evidence without simulation."""
from __future__ import annotations

import argparse
from dataclasses import fields
import json
import os
from pathlib import Path
import sys
from typing import Mapping, Sequence

import numpy as np
import yaml

from ..recording.reader import recording_path, read_recording
from ..recording.schema import ROLE_SCENE, RecordingError, scene_path
from .observation_reader import open_observation_artifact
from .replay_observation import save_observation_artifact
from .audio_report import (
    energy_audit as _energy_audit, event_metrics as _event_metrics,
    wav_metrics as _wav_metrics,
)
from ...sensors.audio.pbr_engine.core.observation import CausalSceneObservation
from ...sensors.audio.pbr_engine.render.session import run_streaming_render

EXIT_USAGE = 3
ROOT = Path(__file__).resolve().parents[3]
SAMPLE_RATE = 48000


def _validate_excitation(observation):
    if not observation.microphones:
        raise ValueError(
            "audio observation missing required field: microphones")
    names = tuple(field.name for field in fields(CausalSceneObservation)
                  if field.name.endswith("_48k"))
    finite = all(np.isfinite(getattr(observation, name)).all()
                 for name in names)
    events = any(_renderable_event(event, observation.duration_s)
                 for event in observation.events)
    active = events or observation.friction_sources or any(
        np.any(getattr(observation, name)) for name in names)
    if not finite or not active:
        raise ValueError("audio observation has no finite excitation input")


def _renderable_event(event, duration_s):
    return (np.isfinite(event.time_s)
            and 0.0 <= event.time_s < duration_s
            and np.isfinite(event.energy_j) and event.energy_j > 0.0)


def _recording_inputs(recording):
    channels = recording.schema.channels
    forces = tuple(c for c in channels if c.name.startswith("force."))
    bodies = tuple(c.name for c in channels if c.role == ROLE_SCENE)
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
    from sensetwin.sensors.audio import pbr_engine
    return pbr_engine.PBRPhysicalRenderer(
        pbr_engine.PBRAcousticLibrary(), Path(path))


def _native_path(explicit):
    if explicit or os.environ.get("SENSETWIN_PBR_SDT_LIBRARY"):
        return explicit or os.environ["SENSETWIN_PBR_SDT_LIBRARY"]
    from scripts.build_native import library_path
    return library_path(ROOT / "build" / "native", "pbr_principled")


def _recording_duration(recording):
    if recording.rows <= 0 or not np.isfinite(recording.fps):
        raise ValueError("recording must contain rows and a finite frame rate")
    return recording.rows / float(recording.fps)


def _write_wav(path, audio):
    from ...sensors.audio.pbr_engine.render.pcm import OrderedPCMWriter
    values = np.asarray(audio, dtype=np.float32)
    with OrderedPCMWriter(path, values.shape[0], SAMPLE_RATE) as writer:
        writer.write_window(values, 0)
        writer.commit()
    return float(np.max(np.abs(values))) if values.size else 0.0


def _base_manifest(observation_reader, *, path="", contacts_path="",
                   telemetry_root=None, policy_hash=""):
    scene = observation_reader.scene
    return {
        "path": path, "observation_path": str(observation_reader.path),
        "contacts_path": contacts_path, "telemetry_root": telemetry_root,
        "input_hash": "", "policy_hash": policy_hash,
        "code_hash": "",
        "sample_rate": SAMPLE_RATE, "n_samples": observation_reader.n_samples,
        "channel_count": len(scene.microphones) or 1,
        "window": {"core_s": observation_reader.core_s,
                   "pre_roll_s": observation_reader.pre_roll_s,
                   "tail_s": observation_reader.tail_s},
        "event_count": 0, "friction_chunk_count": 0, "metrics": {},
    }


def _render_observation(observation_reader, out, *, renderer, automatic=None,
                        world=0, duration=None):
    scene = observation_reader.scene
    first = next(observation_reader.iter_windows()).observation
    _validate_excitation(first)
    if automatic is not None:
        from ...sensors.audio.automatic_contact_io import (
            open_automatic_contacts)
        path = str(automatic)
        contact_reader = open_automatic_contacts(path)
        manifest = _base_manifest(
            observation_reader, path=path, contacts_path=path,
            telemetry_root=Path(path).parent)
    else:
        manifest = _base_manifest(observation_reader)
    result = run_streaming_render(manifest, out, renderer=renderer)
    metrics = result.metrics
    metadata = {**metrics, **result}
    summary = metadata.get("modal_energy_summary")
    if summary is not None:
        metadata["modal_energy"] = {"aggregate": summary}
    return {"sample_rate": SAMPLE_RATE,
            "channels": result.channels, "duration": duration,
            "peak": metrics["peak"], "wav": _wav_metrics(out),
            "events_summary": {"count": result.event_count},
            "energy_audit": _energy_audit(scene, metadata),
            "events": result.event_count,
            "friction_sources": result.friction_chunk_count,
            "automatic_contacts": {}, "render_metadata": dict(result)}


def render_replay_audio(recording, observation_reader, out, *, renderer,
                        automatic=None, world=0):
    duration = _recording_duration(recording)
    expected = observation_reader.scene.duration_s
    if abs(expected - duration) > 1.0 / SAMPLE_RATE:
        raise ValueError(f"audio observation duration {expected} "
                         f"does not match recording duration {duration}")
    return _render_observation(
        observation_reader, out, renderer=renderer, automatic=automatic,
        world=world, duration=duration)


def render_observation_file(observation_path, out, *, automatic_path=None,
                            sdt_library=None, world=0):
    artifact = Path(observation_path)
    if not artifact.is_file():
        raise FileNotFoundError(f"missing audio observation: {artifact}")
    with open_observation_artifact(artifact) as reader:
        selected_world = reader.world if world is None else world
        metadata = _render_observation(
            reader, out, renderer=_renderer(_native_path(sdt_library)),
            automatic=automatic_path, world=selected_world,
            duration=reader.scene.duration_s)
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
        automatic_path = _automatic_path(args, run_dir)
        with open_observation_artifact(artifact) as reader:
            metadata = render_replay_audio(
                recording, reader, args.out, renderer=_renderer(
                    _native_path(args.sdt_library)),
                automatic=automatic_path, world=args.world)
    except (OSError, ValueError, RecordingError) as exc:
        print(f"[replay-audio] {exc}", file=sys.stderr)
        return EXIT_USAGE
    metadata.update(inputs)
    metadata.update({"out": str(args.out), "world": args.world,
                     "automatic_contacts_file": str(automatic_path or "")})
    print(json.dumps(metadata, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
