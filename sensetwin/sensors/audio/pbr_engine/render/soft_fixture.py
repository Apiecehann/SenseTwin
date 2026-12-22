"""Simultaneous incident waves at the soft fixture's single pickup."""
from collections import defaultdict
import math

import numpy as np
from ..core.filters import lfilter

from .rigid import modal


def _contacts(bank, fragments, count, mobility):
    contacts = defaultdict(list)
    row = bank.per_event_pickup_gains[0]
    for fragment in fragments:
        event = fragment.half
        packet = fragment.pulse(count, event, ((bank, row),))
        if packet is not None:
            inertia = fragment.mass * mobility
            _schedule(contacts, packet, event.energy_j, inertia, count)
    return contacts


def _schedule(contacts, packet, work, inertia, count):
    at, envelope, _ = packet
    fractions = (envelope / envelope.sum())[:count - at]
    for offset, weight in enumerate(fractions):
        contacts[at + offset].append(
            (math.sqrt(weight * work), math.sqrt(weight * inertia)))


def _scatter(before, rub, incident):
    """Return the rubbing and strike jumps plus all outgoing waves."""
    # The rubbing port engages in proportion to incident kinetic energy.
    total = math.hypot(before, rub)
    root = abs(rub) / total if total else 0.
    ports = [(rub, root), *incident]
    incoming = math.fsum(a * c for a, c in ports)
    inertia = math.fsum(c * c for _, c in ports)
    middle = (before + incoming) / (1 + inertia)
    outgoing = tuple(a - 2 * c * middle for a, c in ports)
    jumps = [c * (a + b) for (a, c), b in zip(ports, outgoing)]
    return jumps[0], math.fsum(jumps[1:]), outgoing


def _rates(bank, sr):
    gamma = math.log(1000.) / bank.rt60_s
    omega = 2 * math.pi * bank.frequency_hz
    return (-gamma + 1j * omega) / sr, gamma / omega


def _evolve(bank, sr, direction, waves, contacts):
    rub, strike = np.zeros((2, len(waves)))
    rate, ratio = _rates(bank, sr)
    # Modal velocity in sqrt(J) coordinates, weighted by pickup direction.
    read = direction**2 * (1. + 1j * ratio)
    state = np.zeros_like(rate)
    previous = 0
    for at in sorted(set(np.flatnonzero(waves)).union(contacts)):
        state *= np.exp(rate * (at - previous))
        before = float(state.real.sum())
        rub[at], strike[at], _ = _scatter(
            before, waves[at], contacts.get(at, ()))
        state += read * (rub[at] + strike[at])
        previous = at
    return rub, strike


def solve(bank, sr, waves, fragments):
    """Jump contributions in the same mass coordinates as driven_modes."""
    row = bank.per_event_pickup_gains[0] / np.sqrt(bank.mass_kg)
    norm = np.linalg.norm(row)
    if norm == 0:
        return np.zeros((2, len(waves)))
    contacts = _contacts(bank, fragments, len(waves), norm**2)
    return _evolve(bank, sr, row / norm, waves, contacts)


def _channels(rate, ratio, jumps):
    state = lfilter([1.], [1., -np.exp(rate)], jumps)
    velocity = (1 + 1j * ratio) * state
    acceleration = (-ratio + 1j) * velocity
    return velocity.real, acceleration.real


def fixture_pressure(bank, jumps, sr):
    """Read both quadratures from the actual signed fixture jumps."""
    if not np.any(jumps):
        return 0.
    row = bank.per_event_pickup_gains[0] / np.sqrt(bank.mass_kg)
    gain = row / np.linalg.norm(row) * np.sqrt(2 / bank.mass_kg)
    rate, ratio = _rates(bank, sr)
    track = _gains(bank, len(jumps))
    out = np.zeros(len(jumps))
    for i, scale in enumerate(gain):
        v, a = _channels(rate[i], ratio[i], jumps)
        value = track[i]
        out += scale * (value.real * v + value.imag * a)
    return out


def _gains(bank, count):
    track = modal._modal_gain_track(bank, count)
    return bank.radiation_gain if track is None else track
