"""Causal A01 microphone from independently measured PBF transfers."""

from dataclasses import dataclass
from math import ceil, expm1, isclose
from typing import Callable

import numpy as np
from scipy.signal import lfilter

from sensetwin.sensors.audio.pbr_engine.core.constants import C_AIR, SR
from sensetwin.sensors.audio.pbr_engine.render.particle_calibration import (
    fit,
)
from sensetwin.sensors.audio.pbr_engine.render.particle_sources import (
    require, vector,
)
from sensetwin.sensors.audio.pbr_engine.render.particle_stream import (
    ParticleStream, Radiation,
)
from sensetwin.sensors.audio.pbr_engine.render.pour_flow import (
    FLOW, FlowStream,
)
from sensetwin.sensors.audio.pbr_engine.render.pour_stream import (
    LEGACY, PRIOR, MixingStream, PourStream,
)
from sensetwin.sensors.audio.pbr_engine.render.pour_jet import (
    ARCHIVED_JET, JET, JetAudit, JetStream,
)

from .aud01_archive import Model, pack, unpack
from .aud01_jet import Ledger
from .aud01_windows import Batch, capture, transfer
from .collector_audio_scene import MIC


def _stream(model):
    args = model.references, model.target, model.seed
    if model.validation in (JET, ARCHIVED_JET):
        archived = model.validation == ARCHIVED_JET
        return JetStream(model.seed, .031, .110, archived=archived)
    if model.validation == FLOW:
        return FlowStream(*args, column_m=_column(0.))
    return _archived(model, args)


def _archived(model, args):
    if model.validation == PRIOR:
        return MixingStream(*args, column_m=_column(0.))
    if model.validation == LEGACY:
        return PourStream(*args, column_m=_column(0.))
    return ParticleStream(*args)


def _column(volume_ml):
    # Interior height plus open-end correction, with a residual headspace.
    depth = volume_ml * 1e-6 / (np.pi * .031 ** 2)
    return max(.02, .110 - depth) + .61 * .029


@dataclass(frozen=True)
class LiquidCalibration:
    model: Model
    measure: Callable[[object], Batch]

    @property
    def reference(self):
        return self.model.validation


@dataclass(frozen=True)
class Block:
    start_sample: int
    pressure_pa: np.ndarray
    audit: JetAudit | Radiation


def _independent(model):
    target = model.target.strip()
    claims = (model.validation, model.response_recording)
    for claim in claims:
        require(claim.strip() and claim.strip() != target,
                "independent validation and propagation required")
    require(type(model.seed) is int, "fixed particle seed required")
    for row in model.references:
        require(row.recording.strip() != target, "target leakage")


def _response(model):
    require(np.array_equal(model.receiver_m, MIC), "wrong receiver")
    require(0 < model.radius_m < np.inf, "invalid response support")
    taps = np.asarray(model.response, dtype=float)
    require(taps.ndim == 1 and np.isfinite(taps).all(), "invalid FIR")
    require(taps.any(), "missing measured receiver response")
    distance = np.linalg.norm(vector(model.center_m) - MIC)
    require(distance > model.radius_m, "receiver overlaps source")
    delay = int((distance - model.radius_m) * SR / C_AIR)
    require(not taps[:delay].any(), "premature airborne arrival")
    return taps


def _sample(t):
    value = t * SR
    if abs(value - round(value)) < 1e-6:
        return round(value)
    return ceil(value)


class Renderer:
    """One measured FIR for sources inside its validated spatial support."""

    def __init__(self, model):
        _independent(model)
        self.model = model
        self.taps = _response(model)
        self.memory = np.zeros(len(self.taps) - 1)
        self.stream = _stream(model)
        self.volume_ml = 0.
        self.pending = ()
        self.index = 0
        self.ledger = Ledger(model)
        self.time = 0.

    def _source(self, window, track):
        source, point = transfer(self.index, window, track)
        distance = np.linalg.norm(point - self.model.center_m)
        require(distance <= self.model.radius_m, "outside response support")
        return source

    def _fill(self, window):
        stream = self.stream
        if isinstance(stream, PourStream):
            rate = window["net_cup_m3_s"] * 1e6
            self.volume_ml += window["net_cup_m3_s"] * window["dt"] * 1e6
            stream.column_m = _column(max(0., self.volume_ml))
            if isinstance(stream, MixingStream):
                alpha = -expm1(-window["dt"] / .075)
                stream.flow_ml_s += alpha * (rate - stream.flow_ml_s)

    def render(self, window):
        require(isclose(window["start"], self.time, abs_tol=1e-12),
                "PBF clock gap")
        start = self.stream.cursor
        self.time += window["dt"]
        count = _sample(self.time) - start
        pressure = self._pressure(window, start, count)
        self.index += 1
        audio, self.memory = lfilter(
            self.taps, [1.], pressure, zi=self.memory,
        )
        require(np.isfinite(audio).all(), "invalid microphone pressure")
        return Block(start, audio[:, None], self.stream.audit)

    def _pressure(self, window, start, count):
        if isinstance(self.stream, JetStream):
            inputs = self.ledger.consume(window)
            pressure = self.stream.render(count)
            self.stream.admit(*inputs)
            return pressure
        current = [self._source(window, t) for t in window["tracks"]]
        ids = {row.identity for row in current}
        require(len(ids) == len(current), "duplicate particle work")
        # Transfers become available at completion of the solver interval.
        pressure, _ = self.stream.render(count, {start: self.pending})
        self._fill(window)
        self.pending = current
        return pressure

    def complete(self, samples):
        require(self.stream.cursor == samples, "incomplete liquid audio")
        require(abs(self.time * SR - samples) < 1e-6, "liquid clock drift")
        # Validate the final interval even when its pulses fall after EOF.
        for row in self.pending:
            for drive in row.drives():
                fit(self.stream.references, drive)


class Subscription:
    kind = "liquid"

    def __init__(self, calibration, append, retain=True):
        self.calibration = calibration
        self.renderer = Renderer(calibration.model)
        self.append = append
        self.windows = [] if retain else None

    def __call__(self, frame):
        batch = self.calibration.measure(frame)
        window = capture(frame, batch)
        self.append(self.renderer.render(window))
        if self.windows is not None:
            self.windows.append(window)

    def complete(self, samples):
        self.renderer.complete(samples)

    def finish(self, samples):
        self.complete(samples)
        return pack(self.calibration.model, self.windows)


def bind_liquid(ctx, calibration, append, *, retain=True):
    require(isinstance(calibration, LiquidCalibration),
            "supply LiquidCalibration with losses and entrainment")
    require(callable(calibration.measure), "missing measurements")
    water = ctx.continuum_water
    require(water.recorder is None, "liquid observer already installed")
    subscription = Subscription(calibration, append, retain)
    water.subscribe(subscription)
    return subscription


def replay_liquid(payload, digest, samples, reference=None):
    model, windows = unpack(payload, digest)
    if reference is not None:
        require(model.validation == reference, "wrong liquid calibration")
    renderer = Renderer(model)
    blocks = [renderer.render(window).pressure_pa for window in windows]
    renderer.complete(samples)
    return np.vstack(blocks)
