"""Empirical bubble clouds and air-column excitation from wall work."""

from math import pi, sqrt

import numpy as np

from ..core.constants import AIR_IMPEDANCE, C_AIR, SR
from .particle_sources import require
from .particle_stream import Event, ParticleStream

LEGACY = "empirical-a01-pour-v2-pending-calibration"
PRIOR = "empirical-a01-pour-v3-pending-calibration"
ENERGY = 4 * pi / (AIR_IMPEDANCE * SR)


def _tone(hz, decay, bend):
    # Smooth attack, then taper over the last of six decay constants.
    t = np.arange(int(6 * decay * SR)) / SR
    u = t / decay
    attack = -np.expm1(-7 * u)
    envelope = attack ** 2 * np.exp(-u) * np.minimum(1., 6 - u)
    cycles = hz * (t + bend * (t + decay * np.expm1(-u)))
    wave = envelope * np.sin(2 * pi * cycles)
    return wave / np.linalg.norm(wave)


class PourStream(ParticleStream):
    """A completed contact powers one packet with stochastic subevents."""

    def __init__(self, references, target, seed, column_m):
        super().__init__(references, target, seed)
        self.column_m = column_m
        self.work = self.emitted = 0.

    def _bubble(self, median):
        # Inverse effective radius in mm, empirical broad size spread.
        radius = self.rng.lognormal(np.log(3260 / median), .52)
        hz = 3260 / np.clip(radius, .62, 10.)
        decay = self.rng.uniform(4., 12.) / hz
        bend = self.rng.uniform(.03, .23)
        return _tone(hz, min(.016, decay), bend)

    def _packet(self, spec):
        rng = self.rng
        require(.02 <= self.column_m <= .15, "unsupported cup column")
        column = C_AIR / (4 * self.column_m)
        cup = _tone(column, rng.uniform(.004, .009), 0.)
        packet = np.zeros(int(.14 * SR))
        packet[:len(cup)] = .55 * cup
        median = sqrt(spec.marks[0].hz * spec.marks[-1].hz)
        for _ in range(4):
            wave = self._bubble(median)
            offset = int(min(.04, rng.exponential(.009)) * SR)
            packet[offset:offset + len(wave)] += rng.normal(.0, .55) * wave
        return column, packet / np.linalg.norm(packet)

    def _schedule(self, item, sample, events):
        name, spec, work = item
        require(name == "wall", "pour prior requires wall work")
        self.work += work
        sample += int(self.rng.integers(1, SR // 300))
        hz, packet = self._packet(spec)
        joules = spec.efficiency * work
        events.append(Event(sample, name, hz, joules))
        gain = self.rng.choice((-1., 1.)) * sqrt(joules / ENERGY)
        self.tails.append((sample - self.cursor, gain * packet))

    def _mix(self, samples):
        pressure = np.zeros(samples)
        tails = []
        for offset, packet in self.tails:
            count = max(0, min(samples - offset, len(packet)))
            pressure[offset:offset + count] += packet[:count]
            if count < len(packet):
                tails.append((max(0, offset - samples), packet[count:]))
        self.tails = tails
        self.emitted += float(pressure @ pressure) * ENERGY
        require(self.emitted <= self.work, "pour exceeds available work")
        return pressure


def _band(hz, center, width):
    ratio = hz / center
    return ratio / np.hypot(1 - ratio**2, width * ratio)


class MixingStream(PourStream):
    """A finite turbulent wake carries each impact into the next."""

    flow_ml_s = 0.

    def _wake(self, column, strength):
        # Broad eddy, cavity and surface bands with viscous rolloff.
        n = SR // 8
        hz = np.fft.rfftfreq(n, 1 / SR)
        shape = .65 * _band(hz, 320 + 180 * strength, .9)
        shape += .38 * _band(hz, column, .34)
        shape += .49 * _band(hz, 1750 + 900 * strength, .85)
        shape /= 1 + (hz / 4600)**4
        spectrum = np.fft.rfft(self.rng.standard_normal(n)) * shape
        t = np.arange(n) / SR
        attack = -np.expm1(-t / (.003 + .009 * strength))
        decay = np.exp(-t / (.022 + .021 * strength))
        taper = np.minimum(1., (n - 1 - np.arange(n)) / (.015 * SR))
        wake = np.fft.irfft(spectrum) * attack * decay * taper
        return wake / np.linalg.norm(wake)

    def _cloud(self, median, strength):
        cloud = np.zeros(SR // 8)
        for _ in range(6 + int(10 * strength)):
            wave = self._bubble(median)
            delay = self.rng.exponential(.014 + .014 * strength)
            offset = min(int(delay * SR), len(cloud) - len(wave))
            cloud[offset:offset + len(wave)] += self.rng.normal() * wave
        return cloud / np.linalg.norm(cloud)

    def _packet(self, spec):
        require(.02 <= self.column_m <= .15, "unsupported cup column")
        column = C_AIR / (4 * self.column_m)
        flow = max(0., self.flow_ml_s)
        strength = flow / (flow + 2.)
        median = sqrt(spec.marks[0].hz * spec.marks[-1].hz)
        cloud = self._cloud(median * (1.25 + strength), strength)
        packet = self._wake(column, strength) + (.53 - .29 * strength) * cloud
        return column, packet / np.linalg.norm(packet)
