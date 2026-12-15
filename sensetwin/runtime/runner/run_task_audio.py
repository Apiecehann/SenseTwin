"""Bounded run-task audio capture using durable framed-binary chunks."""
from __future__ import annotations

import json
from itertools import chain
from pathlib import Path

from sensetwin.runtime.telemetry.framed import (
    BinaryChunkSpool, iter_spool_records,
)
from sensetwin.runtime.telemetry.records import Record
from sensetwin.sensors.audio.automatic_contact_runtime_records import (
    json_value,
)
from sensetwin.learning.visualization.artifact_types import restore_object
from sensetwin.learning.visualization.replay_observation import (
    _TYPES, save_observation_artifact,
)
from sensetwin.sensors.audio.pbr_engine.core.microphone import MicrophoneFrame
from sensetwin.sensors.audio.pbr_engine.core.observation import (
    CausalSceneObservation,
)
from sensetwin.sensors.audio.pbr_engine.physics.group.frames import (
    GroupObjectFrame,
)


class RunTaskAudioCapture:
    """Stream each replay frame immediately; retain no episode frame lists."""

    def __init__(self, env, output_dir, observer, *, spool_factory=None,
                 record_factory=None):
        self.env = env
        self.output_dir = Path(output_dir)
        self.observer = observer
        self.control_dt = float(env.cfg.sim.dt) * float(env.cfg.decimation)
        self.seed = 0
        self.steps = 0
        self.objects = ()
        self._spool_factory = spool_factory or (
            lambda: BinaryChunkSpool(self.output_dir / "audio_frames.spool"))
        self._spool = None
        self._spool_seq = 0
        self._record_factory = record_factory or _record

    @property
    def frames(self):
        """No full-episode snapshot exists outside the telemetry lane."""
        return ()

    @property
    def mic_frames(self):
        return ()

    def start_episode(self, seed: int) -> None:
        self.seed = int(seed)
        self.steps = 0
        self.objects = self.observer.objects()
        self._close_spool()
        self._append(GroupObjectFrame(0.0, self.objects),
                     self.observer.microphone_frame(0.0))

    def capture_step(self) -> None:
        self.steps += 1
        time_s = self.steps * self.control_dt
        self.objects = self.observer.objects()
        self._append(GroupObjectFrame(time_s, self.objects),
                     self.observer.microphone_frame(time_s))

    def _append(self, frame, mic_frame) -> None:
        if self._spool is None:
            self._spool = self._spool_factory()
        payload = json_value({
            "group_object_frame": frame, "microphone_frame": mic_frame,
        })
        record = self._record_factory(
            "run_task_audio.frame", payload, seq=self._spool_seq)
        self._spool_seq += 1
        self._spool.append(record)

    def finish_episode(self, expected_steps: int) -> None:
        if int(expected_steps) != self.steps:
            raise ValueError(
                f"audio capture has {self.steps} poses but episode counted "
                f"{expected_steps} control steps")
        try:
            self._close_spool()
            source = self.output_dir / "audio_observation.npz"
            self._save_observation(source)
            runtime = getattr(self.env, "_automatic_contact_runtime", None)
            if runtime is not None:
                runtime.set_source_observation_path(source)
            self.env.save_automatic_contacts(
                self.output_dir / "automatic_contacts.npz")
        finally:
            self._spool_seq = 0

    def _save_observation(self, source) -> None:
        first = next(self.iter_frames())
        objects = _restore_frame(
            first["group_object_frame"], GroupObjectFrame).objects
        scene = self._scene(objects)
        records = chain(self._stream_records("group_object_frame",
                                              GroupObjectFrame, "frame"),
                        self._stream_records("microphone_frame",
                                             MicrophoneFrame, "microphone"))
        save_observation_artifact(
            scene, source, stream_records=records, audio_blocks=iter(()))

    def _scene(self, objects):
        duration = self.steps * self.control_dt
        factory = getattr(self.observer, "observation", None)
        if factory is not None:
            return factory(duration, self.seed, objects, (), ())
        return CausalSceneObservation(
            mechanism_kind="group_impact", duration_s=duration,
            n_samples=round(duration * 48000), seed=self.seed,
            group_objects=objects)

    def _stream_records(self, name, frame_type, kind):
        for fields in self.iter_frames():
            yield kind, {"__type__": frame_type.__name__,
                         "fields": fields[name]}

    def iter_frames(self):
        """Sequential replay reader; never returns a full frame list."""
        root = self.output_dir / "audio_frames.spool"
        for record in iter_spool_records(root):
            if record.name != "run_task_audio.frame":
                raise ValueError("unexpected audio replay record")
            yield dict(record.fields)

    def _close_spool(self) -> None:
        spool, self._spool = self._spool, None
        if spool is not None:
            spool.close()


def _record(name, fields, *, seq):
    return Record("event", name, seq=seq, fields=tuple(fields.items()))


def _restore_frame(value, frame_type):
    return restore_object(value, frame_type, {}, _TYPES)


def open_run_task_audio(env, output_dir):
    """Enable scene-owned bounded capture and attach matching contact spool."""
    sensors = getattr(env.cfg, "sensors", None)
    if getattr(sensors, "automatic_contacts", None) is None:
        return None
    observer = _acceptance_observer(env)
    _write_label_record(Path(output_dir), observer.contacts)
    runtime = getattr(env, "_automatic_contact_runtime", None)
    if runtime is not None:
        root = Path(output_dir) / "automatic_contact.spool"
        runtime.attach_spool_factory(lambda: BinaryChunkSpool(root),
                                     record_reader=iter_spool_records,
                                     record_factory=_record)
    return RunTaskAudioCapture(env, output_dir, observer)


def _acceptance_observer(env):
    module = type(env.cfg).__module__
    if module != "sensetwin.envs.audio_motion.collide":
        raise ValueError(
            "automatic run_task audio capture has no acoustic observer for "
            f"config module {module!r}")
    from sensetwin.envs.audio_motion.acceptance_audio import (
        AcceptanceAudioObserver,
    )

    return AcceptanceAudioObserver(env)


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
