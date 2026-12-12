"""Offline audio observation capture for run_task control boundaries."""

from __future__ import annotations

import json
from pathlib import Path

from sensetwin.sensors.audio.pbr_engine.physics.group.frames import (
    GroupObjectFrame,
)


class RunTaskAudioCapture:
    """Retain one episode's poses and save replay inputs before its reset."""

    def __init__(self, env, output_dir, observer):
        self.env = env
        self.output_dir = Path(output_dir)
        self.observer = observer
        self.control_dt = float(env.cfg.sim.dt) * float(env.cfg.decimation)
        self.seed = 0
        self.steps = 0
        self.objects = ()
        self.frames = ()
        self.mic_frames = ()

    def start_episode(self, seed: int) -> None:
        """Start after reset with the reset pose at control time zero."""
        self.seed = int(seed)
        self.steps = 0
        self.objects = self.observer.objects()
        self.frames = (GroupObjectFrame(0.0, self.objects),)
        self.mic_frames = (
            self.observer.microphone_frame(0.0),
        )

    def capture_step(self) -> None:
        """Read all member poses after physics and contact capture complete."""
        self.steps += 1
        time_s = self.steps * self.control_dt
        self.objects = self.observer.objects()
        self.frames = (*self.frames, GroupObjectFrame(time_s, self.objects))
        self.mic_frames = (*self.mic_frames,
                           self.observer.microphone_frame(time_s))

    def finish_episode(self, expected_steps: int) -> None:
        """Persist both replay inputs while the automatic runtime is intact."""
        if int(expected_steps) != self.steps:
            raise ValueError(
                f"audio capture has {self.steps} poses but episode counted "
                f"{expected_steps} control steps")
        duration = self.steps * self.control_dt
        observation = self.observer.observation(
            duration, self.seed, self.objects, self.frames, self.mic_frames)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        from sensetwin.learning.visualization.replay_audio import (
            save_observation_artifact,
        )
        save_observation_artifact(
            observation, self.output_dir / "audio_observation.npz")
        self.env.save_automatic_contacts(
            self.output_dir / "automatic_contacts.npz")


def open_run_task_audio(env, output_dir):
    """Enable scene-owned capture only when automatic contacts are enabled."""
    sensors = getattr(env.cfg, "sensors", None)
    if getattr(sensors, "automatic_contacts", None) is None:
        return None
    module = type(env.cfg).__module__
    if module != "sensetwin.envs.audio_motion.collide":
        raise ValueError(
            "automatic run_task audio capture has no acoustic observer for "
            f"config module {module!r}")
    from sensetwin.envs.audio_motion.acceptance_audio import (
        AcceptanceAudioObserver,
    )

    observer = AcceptanceAudioObserver(env)
    _write_label_record(Path(output_dir), observer.contacts)
    return RunTaskAudioCapture(env, output_dir, observer)


def _write_label_record(output_dir, contacts):
    payload = {
        "shape_members": contacts.shape_members,
        "body_members": contacts.body_members,
        "source": "ready Newton contact recorder label probe",
    }
    (output_dir / "audio_labels.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8")


__all__ = ["RunTaskAudioCapture", "open_run_task_audio"]
