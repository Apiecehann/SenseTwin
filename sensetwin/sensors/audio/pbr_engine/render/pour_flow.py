"""Continuous empirical pour powered by an acoustic energy reservoir."""

from cmath import exp
from dataclasses import replace
from math import expm1, pi, sqrt

import numpy as np
from ..core.filters import lfilter

from ..core.constants import C_AIR, SR
from .particle_sources import require
from .pour_stream import ENERGY, MixingStream

FLOW = "empirical-a01-pour-v4-pending-calibration"
TRANSFER = -expm1(-1 / (.048 * SR))
RELEASE = 1 / (.115 * SR)


class _Band:
    """Damped quadrature response to shared turbulent forcing."""

    def __init__(self, q):
        self.pole = 2 * pi / SR * (1j - .5 / q)
        self.state = 0j

    def step(self, noise, hz):
        pole = exp(self.pole * hz)
        gain = sqrt(2 * (1 - abs(pole)**2))
        self.state = self.state * pole + noise * gain
        return self.state.imag


class _Drift:
    """Low-pass fluctuations of entrained air pocket sizes."""

    def __init__(self, seconds):
        self.alpha = -expm1(-1 / (seconds * SR))
        self.scale = sqrt(self.alpha * (2 - self.alpha))
        self.memory = np.zeros(1)

    def filter(self, noise):
        result, self.memory = lfilter(
            [self.scale], [1., self.alpha - 1], noise, zi=self.memory,
        )
        return result


class FlowStream(MixingStream):
    """Accumulate energy without scheduling pressure transients."""

    def __init__(self, references, target, seed, column_m):
        super().__init__(references, target, seed, column_m)
        self.eddy = _Band(1.15)
        self.cavity = _Band(2.2)
        self.air = _Band(3.2)
        self.shear = _Band(1.7)
        self.slow = _Drift(.042)
        self.fast = _Drift(.009)
        self.store = self.mixing = 0.
        self.power = 1.
        self.filtered = 0.

    def _schedule(self, item, sample, events):
        name, spec, work = item
        require(name == "wall", "pour prior requires wall work")
        self.work += work
        joules = spec.efficiency * work
        self.tails.append((sample - self.cursor, joules))

    def _report(self):
        self.audit = replace(self.audit, nominal_j=self.incoming)
        super()._report()

    def _carrier(self, samples):
        require(.02 <= self.column_m <= .15, "unsupported cup column")
        column = C_AIR / (4 * self.column_m)
        flow = max(0., self.flow_ml_s)
        strength = flow / (flow + 3.)
        noise, jets, a, b = self.rng.standard_normal((samples, 4)).T
        slow = np.tanh(self.slow.filter(a))
        fast = np.tanh(self.fast.filter(b))
        low = 290 + 95 * slow + 65 * strength
        air = 1120 + 370 * slow + 240 * fast + 300 * strength
        shear = 2180 + 530 * fast + 630 * strength
        for x, y, lo, mid, hi in zip(noise, jets, low, air, shear):
            x = float(x)
            body = self.eddy.step(x, float(lo))
            cup = self.cavity.step(x, column)
            bubbles = self.air.step(float(y), float(mid))
            surface = self.shear.step(float(y), float(hi))
            yield (.28 * body + .29 * cup + .63 * bubbles
                   + (.43 + .29 * strength) * surface)

    def _release(self, incoming, carrier):
        self.store += incoming
        transfer = TRANSFER * self.store
        self.store -= transfer
        self.mixing += transfer
        # Debit exactly the emitted energy, even for extreme fluctuations.
        # Smooth surface forcing and distribute release over eddy cycles.
        self.filtered += .41 * (carrier - self.filtered)
        self.power += (self.filtered**2 - self.power) / (.0016 * SR)
        carrier = self.filtered / sqrt(.12 + self.power)
        rate = RELEASE * carrier**2
        amplitude = sqrt(self.mixing * RELEASE / (1 + rate) / ENERGY)
        self.mixing /= 1 + rate
        return amplitude * carrier

    def _mix(self, samples):
        deposits = np.zeros(samples)
        for offset, joules in self.tails:
            deposits[offset] += joules
        self.tails.clear()
        self.incoming = float(np.sum(deposits))
        pressure = np.empty(samples)
        for i, carrier in enumerate(self._carrier(samples)):
            pressure[i] = self._release(float(deposits[i]), carrier)
        return pressure
