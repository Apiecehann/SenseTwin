"""Bind measured Bench audio after settle and publish per control step."""

from copy import copy, deepcopy
from importlib import import_module

import numpy as np

from sensetwin.sensors.audio.audio_sensor import audio_entity_name
from sensetwin.sensors.audio.online_pbr import SR

from .strict_microphone import Stream, microphone
from .strict_recording import (
    OUTPUTS, Recording, WIDTH, close, require, selection,
)


def configure(
    task, factory, *, verify=False, persist=True, outputs=OUTPUTS,
    microphone_model="empirical_reference", microphone_overrides=None,
    microphone_seed=0, microphone_polar=None,
):
    """Return an independent task with a per-attempt calibration factory."""
    require(callable(factory), "provide a settled calibration factory")
    configured = copy(task)
    configured.strict_calibration = factory
    configured.verify_strict_audio = verify
    configured.persist_strict_audio = persist
    configured.strict_microphone = microphone(
        microphone_model, microphone_overrides, microphone_seed,
    )
    configured.strict_polar = microphone_polar
    configured.strict_outputs = selection(outputs)
    return configured


def selected(task, spec, **options):
    if spec is None:
        return task
    module, _, name = spec.partition(":")
    require(all((module, name)), "supply --strict-audio module:factory")
    factory = getattr(import_module(module), name)
    return configure(task, factory, **options)


def _available(ctx, key):
    try:
        return ctx.scene[key] is not None
    except KeyError:
        return False


def _require_source(ctx):
    if getattr(ctx, "continuum_water", None) is not None:
        raise ValueError(
            "Liquid.subscribe requires measured wall and surface losses, "
            "crossings, entrainment, independent marks and propagation"
        )
    if _available(ctx, "beads_0"):
        raise ValueError(
            "bind fill solver points, transfers, independent losses, "
            "grain and bead calibration and propagation"
        )
    require(all(_available(ctx, k) for k in ("ukulele", "plectrum")),
            "unsupported scene: supply attested solver points, loaded "
            "ports, materials, support response and verified work. "
            "A04 diagnostics cannot establish acoustic passivity")


def _sensor(env):
    from .collector_audio_scene import MIC

    names = tuple(env.cfg.sensors.audio_observe)
    require(names == ("mic",), "declare one observed Bench mic")
    sensor = env.scene[audio_entity_name("mic")]
    cfg = sensor.cfg
    require(cfg.sample_rate == SR, "expected 48 kHz Bench receiver")
    require(cfg.bind == "world" and np.array_equal(cfg.pos, MIC),
            "calibrate the fixed Bench listener")
    return sensor


def needs_fill(task):
    return (getattr(task, "task_id", "") == "aud_03_shake_classify_canister"
            and getattr(task, "strict_calibration", None) is not None)


def _binding(env, ctx, task):
    if needs_fill(task):
        from .aud03_adapter import bind_fill
        return bind_fill, env
    water = getattr(ctx, "continuum_water", None)
    if callable(getattr(water, "subscribe", None)):
        from .aud01_adapter import bind_liquid
        return bind_liquid, ctx
    _require_source(ctx)
    from .aud05_strings import bind_frame
    return bind_frame, ctx


def start(env, ctx, task):
    factory = getattr(task, "strict_calibration", None)
    if factory is None:
        return False
    bind, owner = _binding(env, ctx, task)
    sensor = _sensor(env)
    model = factory(ctx)
    mic = task.strict_microphone.bind(model, sensor.cfg, task.strict_polar)
    receiver = Receiver(env, sensor, mic)
    receiver.verify = getattr(task, "verify_strict_audio", False)
    receiver.drive = bind(owner, model, receiver.append)
    receiver.sensor.publish_pressure_features(receiver.stream.mel.patch)
    env._preview_audio = ctx.strict_receiver = receiver
    return True


def publish(env, ctx):
    receiver = getattr(ctx, "strict_receiver", None)
    if receiver is not None:
        receiver.commit(env)


def finish_attempt(ctx, frames, success, metrics):
    """Only successful attempts produce strict recording evidence."""
    if not success:
        return None
    recording = finish(ctx, frames)
    if recording is not None and ctx.strict_receiver.verify:
        metrics["strict_audio_verified"] = True
    return recording


def finish(ctx, frames):
    receiver = getattr(ctx, "strict_receiver", None)
    if receiver is not None:
        return receiver.finish(frames)


def save(recording, path, task=None):
    if recording is not None and getattr(task, "persist_strict_audio", True):
        recording.save(path, getattr(task, "strict_outputs", OUTPUTS))


class Receiver:
    """Expose only the most recent complete scripted microphone patch."""

    verify = False
    recording = None
    archive = None
    evidence = None

    def __init__(self, env, sensor, mic):
        self.microphone = mic
        self.adc = []
        self.sensor = sensor
        self.step = env.sim.get_physics_step_count()
        self.received = 0
        self.blocks = []
        self.pressure = []
        self.observed = []
        cfg = sensor.cfg
        self.stream = Stream(mic, cfg.n_mels, cfg.n_frames)

    def capture_runtime(self, env, batch, forces):
        env._append_work(forces)

    def capture(self, env, summary):
        if getattr(self.drive, "kind", None) == "fill":
            self.drive.capture(summary)
        env._append_work(summary.substep_forces)

    def append(self, block):
        require(block.start_sample == self.received, "receiver clock gap")
        self.blocks.append(block.pressure_pa.copy())
        self.received += len(block.pressure_pa)

    def commit(self, env):
        step = env.sim.get_physics_step_count()
        require(step == self.step + env.cfg.decimation, "physics clock gap")
        expected = (len(self.observed) + 1) * WIDTH
        flush = getattr(self.drive, "flush", None)
        if flush is not None and self.received < expected:
            flush(self.append)
        require(self.received == expected, "missing receiver intervals")
        pressure = np.vstack(self.blocks)
        require(np.isfinite(pressure).all(), "nonfinite pressure")
        trial = deepcopy(self.stream)
        codes, patch = trial.push(pressure)
        require(np.isfinite(patch).all(), "nonfinite features")
        self.sensor.publish_pressure_features(patch)
        observed = self._observe(env, step, patch)
        self.stream = trial
        self.step = step
        self.adc.append(codes)
        self.observed.append(observed.copy())
        self.pressure.append(pressure)
        self.blocks.clear()

    def _observe(self, env, step, patch):
        previous = self.step
        self.step = step
        try:
            return self._check_patch(env, patch)
        finally:
            self.step = previous

    def _check_patch(self, env, patch):
        from sensetwin.envs.audio_sensed import audio_source_sensed
        sensed = audio_source_sensed(env, "mic", {})
        observed = sensed["values"][0, ..., 0]
        require(observed.shape == patch.shape, "microphone shape mismatch")
        require(np.isfinite(observed).all(), "nonfinite microphone read")
        if self.verify:
            require(close(patch, observed),
                    "microphone disagreement")
        return observed

    def read(self, env, sensor):
        require(sensor is self.sensor, "unregistered microphone")
        require(self.step == env.sim.get_physics_step_count(),
                "missing current pressure")
        return sensor

    def finish(self, frames):
        require(frames == len(self.observed), "incomplete microphone read")
        payload, digest = self.drive.finish(frames * WIDTH)
        model = self.drive.calibration
        require(model.reference.strip(), "missing calibration reference")
        identity = self.microphone.fingerprint(self.stream.mel.patch.shape)
        recording = Recording(
            payload, digest, model.reference,
            getattr(model, "tension_n_rad", None),
            np.stack(self.pressure), np.stack(self.observed),
            np.stack(self.adc), self.microphone, identity,
            getattr(self.drive, "kind", "strings"),
        )
        if self.verify:
            recording.verify()
            self.recording = recording
        return recording
