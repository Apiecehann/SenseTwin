"""Empirical sealed tin resonances for a signed particle stream."""

from dataclasses import dataclass
from math import pi, sqrt

import numpy as np
from scipy.signal import butter, fftconvolve, sosfilt, sosfreqz

from ..core.constants import C_AIR, SR
from .kernels.modes import finite_sum
from .particle_stream import Event, ParticleStream, pressure_scale, require


@dataclass(frozen=True)
class Tin:
    radius: float
    height: float
    air_length: float
    mass: float
    fill_mass: float
    density: float
    young: float
    poisson: float

    def bending_hz(self):
        area = 2 * pi * self.radius * (self.height + self.radius)
        gauge = self.mass / (area * self.density)
        modulus = self.young / (1 - self.poisson ** 2)
        bending = gauge * sqrt(modulus / (12 * self.density))
        return bending / (2 * pi * self.radius ** 2)

    def modes(self, grain):
        # Inextensional ring, split by the seam, plus lid and axial air.
        base = self.bending_hz()
        n = np.arange(2., 8.)
        ring = base * n * (n ** 2 - 1) / np.sqrt(n ** 2 + 1)
        lid = 10.22 * base
        axial = C_AIR / (2 * self.air_length)
        load = self.fill_mass / self.mass
        hz = np.r_[ring, ring[:3] * 1.028, lid, axial]
        hz /= sqrt(1 + load * (.12 + .2 * grain))
        # Hand grip and distributed grain loading shorten the free decay.
        decay = .027 / (1 + load * (1.4 + 7 * grain))
        tau = decay / (1 + (hz / 2300) ** 1.4)
        return hz, tau


def _response(tin, grain, rng):
    hz, tau = tin.modes(grain)
    n = int(8 * SR * max(tau))
    w = 2 * pi * hz / SR
    rate = -2 / (SR * tau)
    # Expected squared response for independent unit-variance modal draws.
    dc = finite_sum(rate, n)
    harmonic = finite_sum(rate + 2j * w, n).real
    weights = hz / np.hypot(hz, 520)
    weights /= 1 + (hz / (1850 + 1450 * grain)) ** 2
    weights[-2:] *= (1.35, .72)
    variance = np.sum(weights**2 * (dc - harmonic)) / 2
    gains = rng.normal(size=len(hz)) * weights / sqrt(variance)
    time = np.arange(n)
    waves = np.sin(w[:, None] * time)
    waves *= np.exp(time * rate[:, None] / 2)
    return np.sum(waves * gains[:, None], axis=0)


def _contact(mark, grain, rng, nominal):
    # One tapered tap or a cloud of unresolved delayed taps.
    width = mark.samples
    # The discrete half-sine has area csc(pi / (2 * width)).
    impulse = pressure_scale(nominal) * np.sin(pi / (2 * width))
    tap = impulse * np.sin(pi * (np.arange(width) + .5) / width)
    if not grain:
        return tap
    t = np.arange(round(.047 * SR)) / SR
    cloud = rng.normal(size=len(t)) * np.exp(-t / .014)
    cloud *= rng.random(len(t)) < .11
    cloud[0] = 1.
    variance = 1 + .11 * (finite_sum(-2 / (.014 * SR), len(t)) - 1)
    return np.convolve(tap / sqrt(variance), cloud)


class TinStream(ParticleStream):
    """Use the particle admission checks with a shared ringing pressure."""

    def __init__(self, references, target, seed, tin):
        super().__init__(references, target, seed)
        self.tin = tin

    def _schedule(self, item, sample, events):
        name, spec, work = item
        grain = name == "grain"
        require(grain or name == "bead", "unknown tin excitation")
        count = self.rng.poisson(spec.events_per_j * work) if grain else 1
        self._strikes(name, spec, work, sample, events, count)

    def _strikes(self, name, spec, work, sample, events, count):
        grain = name == "grain"
        for _ in range(count):
            mark = self.rng.choice(spec.marks)
            nominal = spec.efficiency * work / count
            events.append(Event(sample, name, mark.hz, nominal))
            response = _response(self.tin, grain, self.rng)
            force = _contact(mark, grain, self.rng, nominal)
            pulse = fftconvolve(response, force)
            self.tails.append((sample - self.cursor, pulse))


def _variance(band):
    """Stationary output variance for white unit-variance excitation."""
    _, transfer = sosfreqz(band, worN=4096)
    return float(np.mean(abs(transfer)**2))


def _bed(tin, diameter, rng, nominal):
    # Random contact phases across many parallel sliding tracks.
    t = np.arange(round(.245 * SR)) / SR
    rate = 160 * .08 / diameter
    probability = -np.expm1(-rate / SR)
    taps = rng.normal(size=t.size)
    taps *= rng.random(t.size) < probability
    # Approximate the two decay integrals before exciting the filters.
    tau = .066
    duration = tau * (.5 * (1 + .37**2) + 1.65**2 / 3)
    taps *= pressure_scale(nominal / (SR * duration * probability))
    roll = sosfilt(_ROLL, taps / sqrt(_variance(_ROLL)))
    fine = sosfilt(_FINE, taps / sqrt(_variance(_FINE)))
    shell = fftconvolve(taps, _response(tin, True, rng))[:len(t)]
    attack = -np.expm1(-t / .014)
    settling = np.exp(-t / rng.uniform(.052, .080))
    slide = roll + .37 * shell
    texture = slide * settling + 1.65 * fine * settling ** 1.5
    return texture * attack * np.minimum(1, (.245 - t) / .035)


_ROLL = butter(3, (420, 1550), 'bandpass', fs=SR, output='sos')
_FINE = butter(4, (1350, 3500), 'bandpass', fs=SR, output='sos')


class SandStream(TinStream):
    """A rolling texture driven by each parcel."""

    def __init__(self, references, target, seed, tin):
        super().__init__(references, target, seed, tin)
        self.bed_rng = np.random.default_rng(
            np.random.SeedSequence(seed).spawn(1)[0])
        self.diameter = 2 * next(
            r.drive.radius_m for r in self.references
            if r.drive.process == "grain")

    def _strikes(self, name, spec, work, sample, events, count):
        if name == "bead":
            return super()._strikes(name, spec, work, sample, events, count)
        # Preserve v2 draws for all subsequent resolved strikes.
        for _ in range(count):
            self.rng.choice(spec.marks)
            self.rng.normal(size=len(self.tin.modes(True)[0]))
            size = round(.047 * SR)
            self.rng.normal(size=size)
            self.rng.random(size)
        nominal = spec.efficiency * work
        events.append(Event(sample, name, spec.marks[0].hz, nominal))
        self._grain(sample - self.cursor, nominal)

    def _grain(self, offset, nominal):
        pulse = _bed(self.tin, self.diameter, self.bed_rng, nominal)
        self.tails.append((offset, pulse))


def _settling():
    time = np.arange(round(.46 * SR)) / SR
    # Empirical transit and settling times of the moving bed.
    taper = np.minimum(1, (.46 - time) / .08)
    # Prescribed envelope. Integral of t² exp(-2t/tau) is tau³/4.
    tau = .089
    amplitude = 2 / sqrt(SR * tau**3)
    return amplitude * time * np.exp(-time / tau) * taper


_SETTLING = _settling()


class ShearStream(SandStream):
    """One continuous carrier modulated by signed contact excitations."""

    def __init__(self, references, target, seed, tin):
        super().__init__(references, target, seed, tin)
        # Assumed sliding speed in m/s divided by grain spacing.
        cutoff = np.clip(.92 / self.diameter, 2400, 7500)
        self.band = butter(3, (1450, cutoff), 'bandpass',
                           fs=SR, output='sos')
        self.state = np.zeros((len(self.band), 2))
        self.signs = np.random.default_rng(
            np.random.SeedSequence(seed).spawn(2)[1])
        self.drive = np.empty(0)
        self.texture_gain = 1 / sqrt(_variance(self.band))

    def _grain(self, offset, nominal):
        stop = offset + len(_SETTLING)
        if stop > len(self.drive):
            self.drive = np.pad(self.drive, (0, stop - len(self.drive)))
        phase = self.signs.choice((-1., 1.))
        excitation = phase * pressure_scale(nominal)
        self.drive[offset:stop] += excitation * _SETTLING

    def _mix(self, samples):
        pressure = super()._mix(samples)
        noise = self.bed_rng.standard_normal(samples) * self.texture_gain
        carrier, self.state = sosfilt(self.band, noise, zi=self.state)
        drive = self.drive[:samples]
        pressure[:len(drive)] += carrier[:len(drive)] * drive
        self.drive = self.drive[samples:]
        return pressure


def _selection(rows):
    # Match ParticleStream ordering of resolved strikes before pooled sand.
    for row in sorted(rows, key=lambda item: item.identity):
        if row.drive.process == "bead":
            yield row.excluded


class DiagnosticStream(ShearStream):
    """A03 comparison with one selection per resolved bead drive."""

    def render(self, samples, groups):
        self.selection = iter([
            flag for _, rows in sorted(groups.items())
            for flag in _selection(rows)
        ])
        return super().render(samples, groups)

    def _schedule(self, item, sample, events):
        name, spec, _ = item
        if name == "bead" and next(self.selection):
            self.rng.choice(spec.marks)
            _response(self.tin, False, self.rng)
            return
        super()._schedule(item, sample, events)
