"""Empirical jet entrainment and open cup pressure at one metre."""

from math import exp, expm1, isfinite, pi, sqrt

import numpy as np
from scipy.signal import iirpeak, lfilter

from ..core.constants import AIR_IMPEDANCE, C_AIR, SR
from .particle_sources import require
from .pour_flow import _Band
from .pour_stream import ENERGY, _tone

JET = "empirical-a01-pour-v5-pending-calibration"
WATER_IMPEDANCE = 998 * 1480
TRANSMISSION = 2 * AIR_IMPEDANCE / (WATER_IMPEDANCE + AIR_IMPEDANCE)
YIELD = 1e-6
MIX_SAMPLES = .081 * SR
LEAK = exp(-1 / MIX_SAMPLES)
TAIL = SR // 15


def _bubble(rng, radius_mm):
    # Minnaert at atmospheric pressure, small positive detachment chirp.
    hz = 3260 / max(.24, radius_mm)
    duration = rng.uniform(3.2, 6.3) / hz
    wave = _tone(hz, duration, rng.uniform(.065, .23))
    # Empirical relative weight for unresolved daughter bubbles.
    return wave * radius_mm


def _cluster(rng, radius, column):
    # Simultaneous surface displacement and nearby submerged pockets.
    wave = np.zeros(TAIL)
    for index in range(9):
        size = radius / (1 + index * rng.uniform(.15, .54))
        tone = _bubble(rng, size)
        offset = int(SR * min(.012, index * rng.exponential(.00079)))
        wave[offset:offset + len(tone)] += rng.normal() * tone
    # Surface motion drives air directly through velocity continuity.
    wave *= TRANSMISSION / np.linalg.norm(wave)
    drive = wave.copy()
    drive[:12] += np.hanning(12) * AIR_IMPEDANCE / WATER_IMPEDANCE
    mouth = lfilter(*iirpeak(column, 14., fs=SR), drive)
    if 3 * column < 18000:
        overtone = lfilter(*iirpeak(3 * column, 19., fs=SR), drive)
        mouth -= .28 * overtone
    total = wave + rng.lognormal(1.61, .85) * mouth
    return total / np.linalg.norm(total)


class JetStream:
    """One completed arrival interval may fund only subsequent samples."""

    def __init__(self, seed, radius_m, height_m):
        require(.005 <= radius_m <= .5, "invalid jet vessel radius")
        require(.01 <= height_m <= 1., "invalid jet vessel height")
        self.radius = radius_m
        self.height = height_m
        self._fill(0.)
        noise, arrivals = np.random.SeedSequence(seed).spawn(2)
        self.noise = np.random.default_rng(noise)
        self.rng = np.random.default_rng(arrivals)
        self.hazard = self.rng.exponential()
        self.surface = _Band(1.8)
        self.mouth = _Band(4.)
        self.cursor = self.clusters = 0
        self.work = self.emitted = self.budget = 0.
        self.mixing = self.flow = self.momentum = 0.
        self.shear_energy = 0.
        self.tails = np.zeros(TAIL)

    def _fill(self, volume):
        self.depth = min(self.height, 1e-6 * volume / (pi * self.radius**2))
        length = self.height - self.depth + .61 * self.radius
        self.column_hz = min(16000., C_AIR / (4 * length))

    def admit(self, dt, volume_ml, inlet_ml_s, speed_m_s, work_j):
        data = (volume_ml, inlet_ml_s, speed_m_s, work_j)
        require(isfinite(dt) and dt > 0, "invalid jet interval")
        require(all(map(isfinite, data)), "nonfinite jet evidence")
        require(min(data) >= 0, "negative jet evidence")
        self._fill(volume_ml)
        alpha = -expm1(-dt / .033)
        self.flow += alpha * (inlet_ml_s - self.flow)
        momentum = inlet_ml_s * speed_m_s
        self.momentum += alpha * (momentum - self.momentum)
        self.work += work_j
        self.budget += YIELD * work_j
        # Leave headroom for coherent addition and turbulent radiation.
        self.mixing += .15 * YIELD * work_j

    def _capture(self, speed):
        # Local interface deformation allows pockets in a thin film.
        limit = min(4.8, 1.95 + 500 * self.depth)
        jet_mm = sqrt(self.flow / (pi * max(.01, speed)))
        median = min(limit, 1.45 + .55 * jet_mm)
        radius = min(limit, median * self.rng.lognormal(0., .35))
        packet = _cluster(self.rng, radius, self.column_hz)
        fraction = min(.82, .085 * self.rng.lognormal(0., 1.36))
        released = self.mixing * fraction
        self.mixing -= released
        self.clusters += 1
        sign = self.rng.choice((-1., 1.))
        return packet * (sign * sqrt(released / ENERGY))

    def _surface(self, value, hz):
        air = self.mouth.step(value, self.column_hz)
        shear = self.surface.step(value, hz)
        self.shear_energy += (self.mixing - self.shear_energy) / (.006 * SR)
        power = self.shear_energy / (MIX_SAMPLES * ENERGY)
        return sqrt(power) * .145 * (shear + .6 * air)

    def render(self, count):
        require(count > 0, "empty jet interval")
        speed = self.momentum / max(1e-12, self.flow)
        output = np.zeros(count + len(self.tails))
        output[:len(self.tails)] = self.tails
        hz = 2200 + 2600 * speed / (1 + speed)
        # Integrate the entrainment hazard on the audio clock.
        rate = 149 * self.flow / (self.flow + 4) * speed / (speed + .5)
        for i, noise in enumerate(self.noise.standard_normal(count)):
            self.hazard -= rate / SR
            if self.hazard <= 0:
                packet = self._capture(speed)
                output[i:i + len(packet)] += packet
                self.hazard += self.rng.exponential()
            output[i] += self._surface(float(noise), hz)
            self.mixing *= LEAK
        self.tails = output[count:].copy()
        pressure = output[:count]
        # Fixed allowance and nonnegative debits bound every prefix.
        self.emitted += ENERGY * float(pressure @ pressure)
        require(self.emitted <= self.budget, "jet exceeds acoustic yield")
        self.cursor += count
        return pressure
