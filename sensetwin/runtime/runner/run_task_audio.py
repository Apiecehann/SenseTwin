"""Offline audio observation capture for run_task control boundaries."""

from __future__ import annotations

import json
from pathlib import Path

from sensetwin.sensors.audio.automatic_contact_runtime import _json_value
from sensetwin.sensors.audio.pbr_engine.physics.group.frames import (
    GroupObjectFrame,
)


class RunTaskAudioCapture:
    """Retain one episode's poses and save replay inputs before its reset."""

    def __init__(self, env, output_dir, observer, *, spool_factory=None,
                 record_factory=None):
        self.env = env
        self.output_dir = Path(output_dir)
        self.observer = observer
        self.control_dt = float(env.cfg.sim.dt) * float(env.cfg.decimation)
        self.seed = 0
        self.steps = 0
        self.objects = ()
        self._frames: list[GroupObjectFrame] = []
        self._mic_frames: list[object] = []
        self._spool_factory = spool_factory
        self._spool = None
        self._spool_seq = 0
        self._record_factory = record_factory

    @property
    def frames(self) -> tuple[GroupObjectFrame, ...]:
        """Return one immutable pose snapshot at an observation boundary."""
        return tuple(self._frames)

    @property
    def mic_frames(self) -> tuple[object, ...]:
        """Return one immutable microphone snapshot."""
        return tuple(self._mic_frames)

    def start_episode(self, seed: int) -> None:
        """Start after reset with the reset pose at control time zero."""
        self.seed = int(seed)
        self.steps = 0
        self.objects = self.observer.objects()
        self._close_spool()
        self._frames.clear()
        self._mic_frames.clear()
        self._append(GroupObjectFrame(0.0, self.objects),
                     self.observer.microphone_frame(0.0))

    def capture_step(self) -> None:
        """Read all member poses after physics and contact capture complete."""
        self.steps += 1
        time_s = self.steps * self.control_dt
        self.objects = self.observer.objects()
        self._append(GroupObjectFrame(time_s, self.objects),
                     self.observer.microphone_frame(time_s))

    def _append(self, frame, mic_frame) -> None:
        if self._spool_factory is None:
            self._frames.append(frame)
            self._mic_frames.append(mic_frame)
            return
        if self._spool is None:
            self._spool = self._spool_factory()
        payload = _json_value({
            "group_object_frame": frame, "microphone_frame": mic_frame,
        })
        record = self._record_factory(
            "run_task_audio.frame", payload, seq=self._spool_seq)
        self._spool_seq += 1
        self._spool.append(record)

    def finish_episode(self, expected_steps: int) -> None:
        """Persist both replay inputs while the automatic runtime is intact."""
        if int(expected_steps) != self.steps:
            raise ValueError(
                f"audio capture has {self.steps} poses but episode counted "
                f"{expected_steps} control steps")
        try:
            if self._spool is not None:
                self._close_spool()
            else:
                self._save_observation()
            self.env.save_automatic_contacts(
                self.output_dir / "automatic_contacts.npz")
        finally:
            self._frames.clear()
            self._mic_frames.clear()

    def _save_observation(self) -> None:
        duration = self.steps * self.control_dt
        observation = self.observer.observation(
            duration, self.seed, self.objects, self.frames, self.mic_frames)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        from sensetwin.learning.visualization.replay_audio import (
            save_observation_artifact,
        )
        save_observation_artifact(
            observation, self.output_dir / "audio_observation.npz")

    def _close_spool(self) -> None:
        spool, self._spool = self._spool, None
        self._spool_seq = 0
        if spool is not None:
            spool.close()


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
