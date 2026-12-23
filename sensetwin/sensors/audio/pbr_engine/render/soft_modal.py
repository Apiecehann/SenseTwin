"""Independent energy integration for the soft renderer's impulse poles."""
from __future__ import annotations

from dataclasses import dataclass, field
import math

import numpy as np
from ..core.filters import lfilter

from ..core.constants import AIR_IMPEDANCE, SR
from ..core.contact_law import reduced_modulus
from .rigid import modal
from .rigid.receiver import latency


def _decay_integral(amplitude, rate):
    """Integrate Re(A exp(rate t)) squared over one sample."""
    dc = np.expm1(2 * rate.real / SR) / (2 * rate.real)
    wave = np.expm1(2 * rate / SR) / (2 * rate)
    return .5 * (abs(amplitude)**2 * dc + (amplitude**2 * wave).real)


def _response(hz, rt, mass, jump):
    gamma = math.log(1000.) / rt
    omega = 2 * math.pi * hz
    rate = complex(-gamma, omega)
    pole = np.exp(rate / SR)
    state = lfilter([1.], [1., -pole], jump)
    amplitude = state * complex(1., gamma / omega)
    integral = _decay_integral(amplitude, rate)
    mean_momentum = mass * (amplitude.real - .5 * jump)
    position = (state * pole).imag / omega
    velocity = (amplitude * pole).real
    stored = .5 * mass * (velocity**2 + abs(rate)**2 * position**2)
    return mean_momentum, stored, integral


@dataclass(frozen=True)
class BankBalance:
    """One resting bank advanced under all its simultaneous impulses."""

    input_work_j: float
    closing_storage_j: float
    total_decay_j: float
    radiated_j: float | None
    internal_loss_j: float | None
    max_residual_j: float
    tolerance_j: float

    def check(self):
        residual = self.input_work_j - self.closing_storage_j
        error = abs(residual - self.total_decay_j)
        if not max(self.max_residual_j, error) <= self.tolerance_j:
            raise ValueError("Soft bank balance exceeds tolerance")
        _check_split(self.closing_storage_j, self.total_decay_j)
        if self.internal_loss_j is not None:
            self._check_losses()

    def _check_losses(self):
        _check_split(self.radiated_j, self.internal_loss_j)
        error = self.total_decay_j - self.radiated_j - self.internal_loss_j
        if not abs(error) <= self.tolerance_j:
            raise ValueError("Soft bank losses exceed tolerance")


def _check_split(radiated, loss):
    if not (radiated >= 0 and loss >= 0):
        raise ValueError("Invalid soft bank damping split")


class _Balance:
    def __init__(self, count):
        self.storage = np.zeros(count)
        self.decay = np.zeros(count)
        self.radiated = 0.
        self.loss = 0.

    def add(self, bank, i, stored, integral):
        self.storage += stored
        damping = 2 * bank.mass_kg[i] * math.log(1000.) / bank.rt60_s[i]
        self.decay += damping * integral
        if bank.radiation_resistance is None:
            self.radiated = self.loss = None
            return
        resistance = bank.radiation_resistance[i]
        _check_split(resistance, damping - resistance)
        self.radiated += resistance * integral.sum()
        self.loss += (damping - resistance) * integral.sum()

    def summary(self, work):
        supplied = np.cumsum(work)
        spent = self.storage + np.cumsum(self.decay)
        error = np.max(abs(supplied - spent), initial=0.)
        scale = np.max(spent, initial=0.)
        tolerance = 64 * np.finfo(float).eps * len(work) * scale
        return BankBalance(
            work.sum(), self.storage[-1], self.decay.sum(),
            self.radiated, self.loss, error, tolerance)


@dataclass
class BankDrives:
    """Sparse impact pulses and optional continuous fixture drive."""

    bank: object
    strikes: list = field(default_factory=list)
    rubbing: np.ndarray | None = None

    def _rubbing_gain(self):
        bank = self.bank
        if self.rubbing is None:
            return np.zeros_like(bank.mass_kg)
        mode = bank.per_event_pickup_gains[0] / np.sqrt(bank.mass_kg)
        norm = np.linalg.norm(mode)
        if norm == 0:
            return np.zeros_like(mode)
        return mode / norm * np.sqrt(2 / bank.mass_kg)

    def _jumps(self, count, i, gain):
        rub = np.zeros(count)
        if self.rubbing is not None:
            rub[:] = self.rubbing * gain
        strike = np.zeros(count)
        for start, pulse, pickup in self.strikes:
            strike[start:start + len(pulse)] += pulse * pickup[i]
        return rub, strike

    def integrate(self, count):
        balance = _Balance(count)
        rubbing, impact = np.zeros((2, count))
        bank = self.bank
        for i, gain in enumerate(self._rubbing_gain()):
            rub, strike = self._jumps(count, i, gain)
            mean, stored, integral = _response(
                bank.frequency_hz[i], bank.rt60_s[i], bank.mass_kg[i],
                rub + strike)
            rubbing += mean * rub
            impact += mean * strike
            balance.add(bank, i, stored, integral)
        return balance.summary(rubbing + impact), rubbing, impact


def _parameters(count, mass, moving, wall):
    air = AIR_IMPEDANCE
    impedance = math.sqrt(wall.density_kg_m3 * wall.contact_modulus_pa)
    return dict(
        out=np.zeros(count), moving_mass=mass, clip_end=count / SR, air=air,
        transmission=4 * air * impedance / (air + impedance)**2,
        radius=(3 * mass / (4 * math.pi * moving.density_kg_m3))**(1 / 3),
        stiffness=reduced_modulus(moving, wall))


def capture_impacts(drives, direct, events, count, mass, moving, wall,
                    include_direct):
    """Use production pulse timing, including measured residual loads."""
    bank = drives.bank
    params = _parameters(count, mass, moving, wall)
    params["latency"] = latency(bank)
    for i, event in enumerate(events):
        row = modal._pickup_row(bank.per_event_pickup_gains, i, bank)
        prepared = modal._event_pulse(event, params, ((bank, row),))
        if prepared is None:
            continue
        at, pulse, impulse = prepared
        force = impulse * (pulse / pulse.sum())[:count - at]
        drives.strikes.append((at, force, row / bank.mass_kg))
        _direct(direct, event, prepared, params, include_direct)


def _direct(direct, event, prepared, params, include_direct):
    if include_direct:
        at, pulse, impulse = prepared
        key = () if event.position_m is None else tuple(event.position_m)
        params["out"] = direct[key]
        modal._accumulate_direct(event, pulse, impulse, at, params)
