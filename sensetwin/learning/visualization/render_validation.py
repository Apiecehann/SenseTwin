"""Duration-bounded finalization manifests and excitation validation."""
from __future__ import annotations

from contextlib import contextmanager, nullcontext
from dataclasses import fields
from tempfile import TemporaryDirectory
from uuid import uuid4

import numpy as np


def observation_context(observation):
    if hasattr(observation, "scene"):
        return nullcontext(observation)
    from .observation_reader import open_observation_artifact
    return open_observation_artifact(observation)


def finalization_manifest(observation, automatic):
    if automatic is None:
        return observation_manifest(observation)
    from sensetwin.sensors.audio.automatic_contact_io import (
        open_automatic_contacts)
    from sensetwin.sensors.audio.automatic_contact_provenance import (
        file_sha256)
    path = str(automatic)
    contacts = open_automatic_contacts(path)
    policy_hash = contacts.manifest["policy_hash"]
    code_hash = contacts.manifest["code_hash"]
    return observation_manifest(
        observation, path=path, contacts_path=path,
        input_hash=file_sha256(path), policy_hash=policy_hash,
        code_hash=code_hash)


def observation_manifest(observation, **provenance):
    return {
        "path": provenance.get("path", ""),
        "observation_path": str(observation.path),
        "contacts_path": provenance.get("contacts_path", ""),
        "telemetry_root": "", "input_hash": provenance.get("input_hash", ""),
        "policy_hash": provenance.get("policy_hash", ""),
        "code_hash": provenance.get("code_hash", ""),
        "sample_rate": observation.sample_rate,
        "n_samples": observation.n_samples,
        "channel_count": observation.channel_count,
        "window": {"core_s": observation.core_s,
                   "pre_roll_s": observation.pre_roll_s,
                   "tail_s": observation.tail_s},
        "event_count": 0, "friction_chunk_count": 0, "metrics": {},
    }


@contextmanager
def telemetry_context(manifest):
    if not manifest["path"]:
        yield manifest
        return
    prefix = f"sensetwin-render-{uuid4().hex}-"
    with TemporaryDirectory(prefix=prefix) as root:
        yield {**manifest, "telemetry_root": root}


def validate_observation_structure(observation) -> None:
    """Validate fixed scene shape before contact application or rendering."""
    if not observation.microphones:
        raise ValueError(
            "audio observation missing required field: microphones")
    names = tuple(item.name for item in fields(type(observation))
                  if item.name.endswith("_48k"))
    finite = all(np.isfinite(getattr(observation, name)).all()
                 for name in names)
    if not finite:
        raise ValueError("audio observation has non-finite base input")


def validate_window_excitation(observation) -> bool:
    names = tuple(item.name for item in fields(type(observation))
                  if item.name.endswith("_48k"))
    finite = all(np.isfinite(getattr(observation, name)).all()
                 for name in names)
    if not finite:
        raise ValueError("audio observation has non-finite excitation input")
    events = any(_renderable_event(event, observation.duration_s)
                 for event in observation.events)
    return events or bool(observation.friction_sources) or any(
        np.any(getattr(observation, name)) for name in names)


def silent_leading_window(observation, modal_state) -> bool:
    """Prove zero output only before any drive, event or modal history."""
    sustained = ("group_holds", "group_loads", "group_preloads",
                 "group_supports", "group_support_preloads")
    evidence = (modal_state, observation.events, observation.friction_sources,
                *(getattr(observation, name, ()) for name in sustained))
    if any(evidence):
        return False
    names = tuple(item.name for item in fields(type(observation))
                  if item.name.endswith("_48k"))
    return not any(np.any(getattr(observation, name)) for name in names)


def validate_first_window(reader) -> None:
    first = next(reader.iter_windows()).observation
    if not validate_window_excitation(first):
        raise ValueError("audio observation has no finite excitation input")


def _renderable_event(event, duration_s):
    return (np.isfinite(event.time_s)
            and 0.0 <= event.time_s < duration_s
            and np.isfinite(event.energy_j) and event.energy_j > 0.0)
