"""Publish the current solved Bench interval to the preview microphone."""

from copy import copy, deepcopy
from dataclasses import replace
from types import SimpleNamespace

import numpy as np

from sensetwin.sensors.audio.audio_sensor import audio_entity_name
from sensetwin.sensors.audio.online_pbr import CausalMel, SR
from sensetwin.sensors.audio.pbr_engine.render.session import RenderSession

from .audio_solver import drive
from .collector_audio_pbr import (
    MIC, _BenchLibrary, _BenchRenderer, _library_path, _voice, _voices,
    measured,
)

TAIL = SR // 2


def place_microphone(sensors):
    """Use the same world listener for preview and driver replay."""
    sensors.entries = tuple(
        replace(entry, bind="world", pos=MIC)
        if entry.kind == "audio" else entry
        for entry in sensors.entries
    )


def _check_capture(env):
    recorder = getattr(env, "_automatic_contact_recorder", None)
    if not getattr(recorder, "capture_substeps", False):
        raise RuntimeError("Bench audio requires solved substep capture")
    specs = env._contact_audio_observer.specs
    if not specs or not all(map(all, specs.values())):
        raise RuntimeError("Bench audio requires resolved contact pairs")


def _local(rows, start, duration):
    for row in rows:
        offset = row.time_s - start
        if not 0 <= offset < duration:
            raise RuntimeError("Bench audio evidence outside current step")
        yield replace(row, time_s=offset)


class _PairSession(RenderSession):
    """Retain the unforced two-body response beyond each committed core."""

    def __init__(self, center):
        renderer = _BenchRenderer(_BenchLibrary(), _library_path())
        super().__init__(renderer, ".", channels=1)
        self.center = tuple(center)
        self.tail = np.zeros(TAIL, dtype=np.float32)

    def trial_core(self):
        trial = super().trial_core()
        trial.tail = self.tail.copy()
        return trial

    def _trim_core(self, audio, observation):
        core = super()._trim_core(audio, observation)
        self.tail += np.asarray(audio).reshape(-1)[core.size:]
        return core

    def advance(self, meta, key, rows, count):
        signal = self.tail[:count].copy()
        self.tail[:-count] = self.tail[count:]
        self.tail[-count:] = 0
        if rows:
            duration = (count + TAIL) / SR
            seed = 42 if measured(rows[0]) else 42 + self.position
            obs, _ = _voice(
                meta, duration, seed, key, rows, center=self.center,
                batch=self.renderer.native_batch)
            signal += self.render_core(
                obs, self.position, core_count=count)[0]
        self.position += count
        return signal


class BenchSession:
    """Run the identical causal synthesis and features on both paths."""

    def __init__(self, bins, frames, *, audit=False):
        self.audit = audit
        self.mel = CausalMel(bins, frames)
        self.sessions = {}
        self.graph = None
        self.position = 0

    def trial(self):
        trial = copy(self)
        trial.sessions = {k: v.trial_core() for k, v in self.sessions.items()}
        if self.graph is not None:
            trial.graph = self.graph.trial()
        trial.mel = copy(self.mel)
        trial.mel.history = self.mel.history.copy()
        trial.mel.patch = self.mel.patch.copy()
        return trial

    def render(self, meta, start, duration, impacts, work):
        if self.graph is not None or any(map(measured, (*impacts, *work))):
            return self._graph(start, duration, impacts, work)
        voices = _voices(
            list(_local(impacts, start, duration)),
            list(_local(work, start, duration)),
        )
        pressure = self._mix(meta, voices, round(duration * SR))
        return pressure, self.mel.push(pressure)

    def _graph(self, start, duration, impacts, work):
        from .aud04_graph_render import GraphSession

        if round(start * SR) != self.position:
            raise ValueError("nonconsecutive A04 clock")
        if self.graph is None:
            self.graph = GraphSession(audit=self.audit)
        stop = self.position + round(duration * SR)
        hit, slip = self.graph.render(self.position, stop, impacts, work)
        self.position = stop
        pressure = hit + slip
        return pressure, self.mel.push(pressure)

    def _mix(self, meta, voices, count):
        for key in voices.keys() - self.sessions.keys():
            session = _PairSession(voices[key][0].position_m)
            session.position = self.position
            self.sessions[key] = session
        pressure = np.zeros(count, dtype=np.float32)
        for key, session in sorted(self.sessions.items()):
            pressure += session.advance(meta, key, voices.get(key), count)
        self.position += count
        return pressure


class PreviewAudio:
    """Keep one feature history and enforce the preview physics clock."""

    def __init__(self, env):
        from .audio_archive import LiveEvidence

        _check_capture(env)
        env._contact_audio_observer.strict = True
        name, = env.cfg.sensors.audio_observe
        self.sensor = env.scene[audio_entity_name(name)]
        cfg = self.sensor.cfg
        self.session = BenchSession(cfg.n_mels, cfg.n_frames)
        self.archive = None
        self.wave = None
        self.step = env.sim.get_physics_step_count()
        self.evidence = LiveEvidence(env, self)
        self.sensor.publish_pressure_features(self.session.mel.patch)

    def _step(self, env):
        step = env.sim.get_physics_step_count()
        if step != self.step + env.cfg.decimation:
            raise RuntimeError("Bench audio requires consecutive intervals")
        return step

    def capture_runtime(self, env, batch, forces):
        if forces is None or forces.contact_points is None:
            raise RuntimeError("missing Bench solver evidence")
        sequence = len(forces.contact_points["duration_s"])
        if self.evidence.header["cumulative"]:
            sequence = batch.capture_sequence
        self.capture(env, SimpleNamespace(
            time_s=batch.time_s, last_sequence=sequence,
            substep_forces=forces))

    def capture(self, env, summary):
        self._step(env)
        self.evidence.capture(env, summary, self.archive is not None)
        self.publish(env)

    def publish(self, env):
        step = self._step(env)
        batch = self.evidence.pending
        cursor = self.evidence.trial()
        observer = env._contact_audio_observer
        work = _work(observer, batch, self.evidence.header)
        trial = self.session.trial()
        pressure, patch = trial.render(
            env.task.audio_meta, batch.start, batch.duration_s,
            work.events[0], work.friction[0])
        staged = copy(self.sensor)
        staged._data = copy(self.sensor._data)
        staged.publish_pressure_features(patch)
        self._record(pressure, staged, work)
        observer.solved = work.solved
        observer.events[0] = work.events[0]
        for world, rows in work.friction.items():
            observer.friction[world].extend(rows)
        self.evidence.commit(cursor)
        self.sensor._data.mel_patch = staged._data.mel_patch
        self.session = trial
        self.pressure = pressure
        self.step = step

    def _record(self, pressure, staged, work):
        if self.archive is not None:
            patch = staged.frames_mel()[0, ..., 0]
            self.archive.write(pressure, patch, work)
        if self.wave is not None:
            self.wave.append(pressure)

    def read(self, env, sensor):
        if sensor is not self.sensor:
            raise RuntimeError("Unregistered Bench preview microphone")
        if self.step != env.sim.get_physics_step_count():
            raise RuntimeError("Missing current Bench contact evidence")
        return sensor


def _work(observer, batch, header):
    work = {world: [] for world in observer.friction}
    staged = SimpleNamespace(specs=observer.specs, friction=work,
                             events={0: list(batch.impacts)},
                             solved=deepcopy(observer.solved))
    context = SimpleNamespace(time_s=batch.start)
    episodes = [SimpleNamespace(context=context)] * len(work)
    drive(staged, episodes, batch.arrays,
          batch.duration_s / header["substeps"], batch.contact_points)
    return staged
