"""Resolve Sonic Collide microphone entries and runtime world poses."""

from __future__ import annotations

import numpy as np

from sensetwin.sensors.audio.audio_entry import measurement_model
from sensetwin.sensors.audio.audio_sensor import audio_entity_name
from sensetwin.sensors.audio.pbr_engine.core.microphone import (
    MicrophonePose, MicrophoneSpec,
)


def microphones():
    """Return the legacy fixed pair when a scene declares no audio entries."""
    poses = (
        MicrophonePose((0.22, -0.38, 0.28)),
        MicrophonePose((0.78, 0.38, 0.28)),
    )
    return tuple(MicrophoneSpec(name, pose) for name, pose in zip(
        ("left", "right"), poses))


def microphone_entries(cfg):
    """Return audio entries in declaration order."""
    return tuple(
        entry for entry in getattr(cfg.sensors, "entries", ())
        if entry.kind == "audio"
    )


def microphone_specs(entries):
    """Build ordered microphone specifications from scene entries."""
    return tuple(
        MicrophoneSpec(
            entry.name,
            MicrophonePose(
                tuple(entry.pos or (0.0, 0.0, 0.0)),
                tuple(entry.rot or (0.0, 0.0, 0.0, 1.0)),
            ),
            model=measurement_model(entry),
            parent_id=entry.bind or "",
        )
        for entry in entries
    )


def resolved_microphone_pose(env, entry):
    """Read one entry's resolved world pose from its scene sensor."""
    sensor = env.scene[audio_entity_name(entry.name)]
    pose = sensor.pose_w()[0]
    if hasattr(pose, "detach"):
        pose = pose.detach().cpu().numpy()
    values = np.asarray(pose, dtype=np.float64)
    return MicrophonePose(tuple(values[:3]), tuple(values[3:7]))
