"""Calibrated fill-only point sources and measured receiver paths."""

from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from sensetwin.sensors.audio.pbr_engine.core.constants import C_AIR
from sensetwin.sensors.audio.pbr_engine.render.particle_calibration import (
    fit, independent,
)
from sensetwin.sensors.audio.pbr_engine.render.particle_stream import (
    ParticleStream, require,
)

from .aud03_fill import FILLS
from .strict_recording import MIC, SR, WIDTH


@dataclass(frozen=True)
class Response:
    recording: str
    center_m: tuple
    coverage_m: float
    receiver_m: tuple
    rate: int
    taps: tuple

    def check(self, target):
        require(self.recording.strip() and self.recording != target,
                "independent receiver response required")
        require(np.array_equal(self.receiver_m, MIC), "wrong receiver")
        require(self.rate == SR, "wrong receiver rate")
        require(0 <= self.coverage_m < np.inf, "missing coverage")
        taps = np.asarray(self.taps, float)
        require(taps.ndim == 1 and np.isfinite(taps).all(), "invalid FIR")
        require(np.any(taps) and taps[0] == 0, "missing propagation delay")
        center = np.asarray(self.center_m)
        require(center.shape == (3,), "invalid receiver region")
        distance = np.linalg.norm(center - MIC) + self.coverage_m
        require(np.flatnonzero(taps)[0] >= distance * SR / C_AIR,
                "premature receiver response")

    def covers(self, point):
        delta = np.asarray(point.vectors[0]) - self.center_m
        return np.linalg.norm(delta) <= self.coverage_m


@dataclass(frozen=True)
class Calibration:
    reference: str
    target: str
    seed: int
    grain_radius_m: float
    references: tuple
    paths: tuple
    measurements: object

    def validate(self):
        require(self.reference.strip() and self.reference != self.target,
                "independent losses required")
        require(0 < self.grain_radius_m < FILLS[1].radius,
                "supply physical grain radius")
        refs = independent(self.references, self.target)
        mechanisms = {(r.drive.process, r.drive.radius_m)
                      for r in refs if r.marks}
        require(("grain", self.grain_radius_m) in mechanisms,
                "missing independent grain statistics")
        require(("bead", FILLS[2].radius) in mechanisms,
                "missing bead calibration")
        require(self.paths, "missing receiver measurements")
        for path in self.paths:
            path.check(self.target)


@dataclass(frozen=True)
class Measurement:
    identity: str
    loss_j: float
    path: int


class Channel:
    def __init__(self, calibration, index):
        self.response = calibration.paths[index]
        self.source = ParticleStream(
            calibration.references, calibration.target,
            [calibration.seed, index],
        )
        self.pending = defaultdict(list)
        self.tail = np.zeros(len(self.response.taps) - 1)

    def schedule(self, point, row):
        require(self.response.covers(point), "outside measured region")
        self.pending[point.end_sample].append(row)

    def render(self, stop):
        groups = {k: self.pending.pop(k) for k in sorted(self.pending)
                  if k < stop}
        pressure, events = self.source.render(WIDTH, groups)
        out = np.convolve(pressure, self.response.taps)
        out[:len(self.tail)] += self.tail
        self.tail = out[WIDTH:].copy()
        return out[:WIDTH], events


class Mixer:
    def __init__(self, model, calibration):
        self.model = model
        self.groups = model.bind()
        calibration.validate()
        self.calibration = calibration
        self.channels = [Channel(calibration, i)
                         for i in range(len(calibration.paths))]
        self.stop = 0
        self.events = []
        self.radiation = []

    def admit(self, point, measured):
        require(self.stop < point.end_sample <= self.stop + WIDTH,
                "fill transfer outside control interval")
        require(isinstance(measured, Measurement),
                "missing independent losses")
        require(measured.identity == point.identity, "wrong loss identity")
        require(0 <= measured.path < len(self.channels),
                "missing receiver path")
        radius = self.calibration.grain_radius_m
        row = point.transfer(self.model, self.groups, radius,
                             measured.loss_j)
        for drive in row.drives():
            fit(self.calibration.references, drive)
        self.channels[measured.path].schedule(point, row)

    def render(self):
        self.stop += WIDTH
        pressure = np.zeros((WIDTH, 1))
        for channel in self.channels:
            block, events = channel.render(self.stop)
            self.events.extend(events)
            self.radiation.append(channel.source.audit)
            pressure[:, 0] += block
        require(np.isfinite(pressure).all(), "invalid receiver pressure")
        return pressure
