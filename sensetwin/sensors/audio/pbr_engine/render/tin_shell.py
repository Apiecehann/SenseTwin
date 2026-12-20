"""Empirical sealed tin resonances for a work-bounded particle stream."""

from dataclasses import dataclass
from math import pi, sqrt

import numpy as np
from scipy.signal import butter, fftconvolve, sosfilt

from ..core.constants import AIR_IMPEDANCE, C_AIR, SR
from .particle_stream import Event, ParticleStream, require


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
    time = np.arange(int(8 * SR * max(tau))) / SR
    gains = rng.normal(size=len(hz))
    # Radial radiation weakens below the first efficient shell partial.
    gains *= hz / np.hypot(hz, 520)
    gains /= 1 + (hz / (1850 + 1450 * grain)) ** 2
    gains[-2:] *= (1.35, .72)
    waves = np.sin(2 * pi * hz[:, None] * time)
    waves *= np.exp(-time / tau[:, None])
    return np.sum(waves * gains[:, None], axis=0)


def _contact(mark, grain, rng):
    # One tapered tap or a cloud of unresolved delayed taps.
    width = mark.samples
    tap = np.sin(pi * (np.arange(width) + .5) / width)
    if not grain:
        return tap
    t = np.arange(round(.047 * SR)) / SR
    cloud = rng.normal(size=len(t)) * np.exp(-t / .014)
    cloud *= rng.random(len(t)) < .11
    cloud[0] = 1.
    return np.convolve(tap, cloud)


def _add(tail, pulse, joules):
    # Solve ||tail + a*pulse||² - ||tail||² = pressure budget.
    budget = joules * SR * AIR_IMPEDANCE / (4 * pi)
    pulse /= np.linalg.norm(pulse)
    cross = tail @ pulse
    gain = budget / (np.hypot(cross, sqrt(budget)) + abs(cross))
    tail += np.copysign(gain, cross) * pulse


class TinStream(ParticleStream):
    """Use the particle admission checks with a shared ringing pressure."""

    def __init__(self, references, target, seed, tin):
        super().__init__(references, target, seed)
        self.tin = tin
        self.pending = np.zeros(0)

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
            emitted = spec.efficiency * work / count
            events.append(Event(sample, name, mark.hz, emitted))
            response = _response(self.tin, grain, self.rng)
            force = _contact(mark, grain, self.rng)
            pulse = fftconvolve(response, force)
            self._queue(sample - self.cursor, pulse, emitted)

    def _queue(self, offset, pulse, emitted):
        stop = offset + len(pulse)
        if stop > len(self.pending):
            self.pending = np.pad(self.pending, (0, stop - len(self.pending)))
        _add(self.pending[offset:stop], pulse, emitted)

    def _mix(self, samples):
        block = np.zeros(samples)
        part = self.pending[:samples]
        block[:len(part)] = part
        self.pending = self.pending[samples:].copy()
        return block


def _unit(x):
    return x / np.linalg.norm(x)


def _bed(tin, diameter, rng):
    # Random contact phases across many parallel sliding tracks.
    t = np.arange(round(.245 * SR)) / SR
    rate = 160 * .08 / diameter
    taps = rng.normal(size=t.size)
    taps *= rng.random(t.size) < -np.expm1(-rate / SR)
    # A softer, slower rolling bed under a finer, earlier rustle.
    roll = sosfilt(_ROLL, taps)
    fine = sosfilt(_FINE, taps)
    shell = fftconvolve(taps, _response(tin, True, rng))[:len(t)]
    attack = -np.expm1(-t / .014)
    settling = np.exp(-t / rng.uniform(.052, .080))
    slide = _unit(roll) + .37 * _unit(shell)
    texture = slide * settling + 1.65 * _unit(fine) * settling ** 1.5
    return texture * attack * np.minimum(1, (.245 - t) / .035)


_ROLL = butter(3, (420, 1550), 'bandpass', fs=SR, output='sos')
_FINE = butter(4, (1350, 3500), 'bandpass', fs=SR, output='sos')


class SandStream(TinStream):
    """A continuous granular bed fed by each parcel work allowance."""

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
        # Reproduce v2 RNG consumption for all subsequent resolved strikes.
        for _ in range(count):
            mark = self.rng.choice(spec.marks)
            _response(self.tin, True, self.rng)
            _contact(mark, True, self.rng)
        emitted = spec.efficiency * work
        events.append(Event(sample, name, spec.marks[0].hz, emitted))
        self._grain(sample - self.cursor, emitted)

    def _grain(self, offset, emitted):
        pulse = _bed(self.tin, self.diameter, self.bed_rng)
        self._queue(offset, pulse, emitted)


def _settling():
    time = np.arange(round(.46 * SR)) / SR
    # Empirical transit and settling times of the moving bed.
    taper = np.minimum(1, (.46 - time) / .08)
    return (time * np.exp(-time / .089) * taper) ** 2


_SETTLING = _settling()


class ShearStream(SandStream):
    """One continuous carrier, with power supplied by closed contacts."""

    def __init__(self, references, target, seed, tin):
        super().__init__(references, target, seed, tin)
        # Assumed sliding speed in m/s divided by grain spacing.
        cutoff = np.clip(.92 / self.diameter, 2400, 7500)
        self.band = butter(3, (1450, cutoff), 'bandpass',
                           fs=SR, output='sos')
        self.state = np.zeros((len(self.band), 2))
        self.texture = np.empty(0)
        self.power = np.empty(0)

    def _extend(self, stop):
        if stop <= len(self.texture):
            return
        size = stop - len(self.texture)
        noise = self.bed_rng.standard_normal(size)
        part, self.state = sosfilt(self.band, noise, zi=self.state)
        self.texture = np.concatenate((self.texture, part))
        self.power = np.pad(self.power, (0, size))

    def _grain(self, offset, emitted):
        stop = offset + len(_SETTLING)
        self._extend(stop)
        region = slice(offset, stop)
        budget = emitted * SR * AIR_IMPEDANCE / (4 * pi)
        weight = np.sum(_SETTLING * self.texture[region] ** 2)
        self.power[region] += _SETTLING * (budget / weight)

    def _mix(self, samples):
        bead = super()._mix(samples)
        self._extend(samples)
        sand = self.texture[:samples] * np.sqrt(self.power[:samples])
        self.texture = self.texture[samples:]
        self.power = self.power[samples:]
        dominant = np.where(abs(sand) > abs(bead), sand, bead)
        return np.copysign(np.hypot(sand, bead), dominant)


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
