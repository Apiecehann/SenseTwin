"""Publish the current solved Bench interval to the preview microphone."""

from dataclasses import replace

import numpy as np

from sensetwin.sensors.audio.audio_sensor import audio_entity_name
from sensetwin.sensors.audio.online_pbr import CausalMel, SR
from sensetwin.sensors.audio.pbr_engine.render.session import RenderSession

from .collector_audio_pbr import (
    MIC, _BenchLibrary, _BenchRenderer, _library_path, _voice, _voices,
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
            obs, _ = _voice(meta, duration, 42 + self.position, key, rows,
                            center=self.center)
            signal += self.render_core(
                obs, self.position, core_count=count)[0]
        self.position += count
        return signal


class BenchSession:
    """Run the identical causal synthesis and features on both paths."""

    def __init__(self, bins, frames):
        self.mel = CausalMel(bins, frames)
        self.sessions = {}
        self.position = 0

    def render(self, meta, start, duration, impacts, work):
        voices = _voices(
            list(_local(impacts, start, duration)),
            list(_local(work, start, duration)),
        )
        pressure = self._mix(meta, voices, round(duration * SR))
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
        _check_capture(env)
        env._contact_audio_observer.strict = True
        name, = env.cfg.sensors.audio_observe
        self.sensor = env.scene[audio_entity_name(name)]
        cfg = self.sensor.cfg
        self.session = BenchSession(cfg.n_mels, cfg.n_frames)
        self.archive = None
        self.step = env.sim.get_physics_step_count()
        self.sensor.publish_pressure_features(self.session.mel.patch)

    def advance(self, env, impacts, work):
        step = env.sim.get_physics_step_count()
        if step != self.step + env.cfg.decimation:
            raise RuntimeError("Bench audio requires consecutive intervals")
        start = env._episodes[0].context.time_s
        duration = env.cfg.sim.dt * env.cfg.decimation
        self.pressure, patch = self.session.render(
            env.task.audio_meta, start, duration, impacts, work)
        self.sensor.publish_pressure_features(patch)
        self.step = step

    def read(self, env, sensor):
        if sensor is not self.sensor:
            raise RuntimeError("Unregistered Bench preview microphone")
        if self.step != env.sim.get_physics_step_count():
            raise RuntimeError("Missing current Bench contact evidence")
        return sensor
