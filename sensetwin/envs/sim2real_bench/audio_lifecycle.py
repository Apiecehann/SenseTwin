"""Contact observer and automatic-contact lifecycle for Bench scenes."""

from __future__ import annotations

from typing import Any, Iterable

from .audio_contact_samples import ContactAudioObserver
from .audio_solver import drive


class ContactAudioLifecycle:
    """Own optional contact sampling across batched episode resets."""

    _rigid_report = None
    _strict_pending = None

    def _reset_automatic_contacts(self) -> None:
        self._rigid_report = None
        self._preview_audio = None
        self._strict_pending = None
        runtime = getattr(self, "_automatic_contact_runtime", None)
        if runtime is not None:
            runtime.reset()

    def capture_automatic_contacts(self) -> None:
        """Drain solved contacts outside physics after one control advance."""
        runtime = getattr(self, "_automatic_contact_runtime", None)
        recorder = getattr(self, "_automatic_contact_recorder", None)
        if not self._needs_capture(runtime, recorder):
            return
        dt = float(self.cfg.sim.dt)
        end = int(self.sim.get_physics_step_count()) * dt
        duration = dt * int(self.cfg.decimation)
        if runtime is not None:
            self._capture_runtime(runtime, end, duration)
            return
        summary = recorder.read_acoustic_summary(end)
        self._read_work(summary)

    def _needs_capture(self, runtime, recorder):
        return any((runtime, recorder)) and not self._retry_audio()

    def _retry_audio(self):
        preview = getattr(self, "_preview_audio", None)
        evidence = getattr(preview, "evidence", None)
        if getattr(evidence, "pending", None) is None:
            return False
        preview.publish(self)
        return True

    def _publish_strict_audio(self):
        from .strict_audio import Receiver

        preview = getattr(self, "_preview_audio", None)
        if isinstance(preview, Receiver):
            self._strict_pending = preview
            self._retry_strict_audio()

    def _retry_strict_audio(self):
        receiver = self._strict_pending
        if receiver is None:
            return False
        receiver.commit(self)
        self._strict_pending = None
        return True

    def _audio_pending(self):
        preview = getattr(self, "_preview_audio", None)
        evidence = getattr(preview, "evidence", None)
        return any((self._strict_pending, getattr(evidence, "pending", None)))

    def _capture_runtime(self, runtime, end, duration):
        index = getattr(runtime, "sample_index", None)
        batch = runtime.capture(self.sim.physics_manager, end, duration)
        if index == getattr(runtime, "sample_index", None):
            return
        preview = getattr(self, "_preview_audio", None)
        if preview is None:
            return self._append_work(runtime.live_forces)
        preview.capture_runtime(self, batch, runtime.live_forces)

    def _read_work(self, summary):
        from sensetwin.sensors.audio import automatic_contact_runtime_summary

        automatic_contact_runtime_summary._reject_incomplete(summary)
        count = self.cfg.sim.physics.num_substeps
        if summary.substep_count != count * self.cfg.decimation:
            raise RuntimeError("Bench solver substep capture incomplete")
        preview = getattr(self, "_preview_audio", None)
        if preview is not None:
            return preview.capture(self, summary)
        self._append_work(summary.substep_forces)

    def _append_work(self, forces):
        observer = getattr(self, "_contact_audio_observer", None)
        if observer is None or forces is None:
            return
        dt = self.cfg.sim.dt / self.cfg.sim.physics.num_substeps
        points = getattr(forces, "contact_points", None)
        drive(observer, self._episodes, forces.arrays, dt, points or {})
        report = getattr(self, '_rigid_report', None)
        if report is not None:
            self._rigid_report = report.capture(points, report.samples)

    def prepare_automatic_contacts(self) -> None:
        """Anchor exact substep clocks before physics advances."""
        runtime = getattr(self, "_automatic_contact_runtime", None)
        recorder = getattr(self, "_automatic_contact_recorder", None)
        if recorder is None:
            return
        if not getattr(recorder, "capture_substeps", False):
            return
        steps = int(self.sim.get_physics_step_count())
        preview = getattr(self, "_preview_audio", None)
        evidence = getattr(preview, "evidence", None)
        index = getattr(runtime, "sample_index", 0)
        recorder.seek_acoustic_clock(
            steps * self.cfg.sim.dt, getattr(evidence, "index", index),
        )

    def save_automatic_contacts(self, path) -> None:
        """Save automatic-contact evidence when this scene enabled it."""
        runtime = getattr(self, "_automatic_contact_runtime", None)
        if runtime is not None:
            runtime.save(path)

    def _reset_contact_audio(self, ids: Iterable[int]) -> None:
        observer = getattr(self, "_contact_audio_observer", None)
        if observer is None:
            return
        worlds = [int(world) for world in ids]
        observer.reset(worlds)
        if len(worlds) == self.num_envs:
            self._contact_audio_observer = None

    def enable_contact_audio(self) -> None:
        from sensetwin.sensors.audio.rigid_work import begin

        task = getattr(self, 'task', None)
        self._rigid_report = begin(getattr(task, 'rigid_work', 'off'))
        observer = getattr(self, "_contact_audio_observer", None)
        if observer is None:
            observer = ContactAudioObserver(
                self.sim.physics_manager,
                self.task.contact_pairs,
                self.num_envs,
            )
            recorder = getattr(self, "_automatic_contact_recorder", None)
            if recorder is not None:
                recorder.reset()
            self._contact_audio_observer = observer
        else:
            observer.reset()

    def drain_contact_audio(self, env_id: int = 0) -> tuple[list, float]:
        observer = getattr(self, "_contact_audio_observer", None)
        if observer is None:
            return [], 0.0
        return observer.drain(env_id)

    def drain_contact_work(self, env_id: int = 0) -> list:
        """Return each dissipative pair interval once."""
        observer = getattr(self, "_contact_audio_observer", None)
        if observer is None:
            return []
        records = observer.friction[env_id]
        observer.friction[env_id] = []
        return records

    def _advance_physics(
        self, steps: int, *, render: bool, sample_contacts: bool = False,
    ) -> None:
        count = max(0, int(steps))
        observer = getattr(self, "_contact_audio_observer", None)
        for sub in range(count):
            self._physics_substep(observer, sub, count, render=render)
            if sample_contacts:
                self._sample_contacts(sub)

    def _physics_substep(
        self, observer: Any, sub: int, count: int, *, render: bool,
    ) -> None:
        if observer is not None:
            observer.capture_pre_step()
        self.sim.step(render=bool(render and sub == count - 1))
        self.scene.update(float(self.cfg.sim.dt))
        if observer is not None:
            self._sample_contact_audio(observer, sub)

    def _sample_contact_audio(self, observer: Any, sub: int) -> None:
        dt = float(self.cfg.sim.dt)
        for world, state in enumerate(self._episodes):
            time_s = state.context.time_s + sub * dt
            observer.sample(time_s, world=world)
