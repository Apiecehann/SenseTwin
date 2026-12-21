"""Opt-in mechanical work check for isolated native rigid impacts."""
import math

import numpy as np

from ...core.constants import SR
from ..modal_energy import ModalEnergyError


def audit_isolated_impact(plan, pulse, seating):
    """Check a complete generated strike, excluding unmatched rigid work."""
    if len(plan.contacts) != 1 or plan.punch_mass_kg > 0.:
        return None
    contact = plan.contacts[0]
    start = math.floor(contact.time_s * SR)
    if contact.measured_load is not None:
        return None
    return _check_complete(plan, contact, pulse, seating[start:])


def _check_complete(plan, contact, pulse, seating):
    if np.any(pulse[len(seating):]):
        return None
    allowance = .5 * contact.mass_eff_kg * contact.velocity_m_s ** 2
    work = math.fsum(_jump_work(bank, pulse, seating)
                     for bank in (plan.body_a, plan.body_b))
    tolerance = 64 * np.finfo(float).eps * len(pulse) * allowance
    if not np.isfinite(work) or work > allowance + tolerance:
        raise ModalEnergyError(
            f"Rigid modal work {work:.8g} J exceeds {allowance:.8g} J")
    return work


def _jump_work(bank, pulse, seating):
    """Sum impulse times midpoint velocity for the native complex poles."""
    omega = 2 * math.pi * bank.frequency_hz
    gamma = math.log(1000.) / bank.rt60_s
    pole = np.exp((-gamma + 1j * omega) / SR)
    state = np.zeros_like(pole)
    impulse = bank.per_event_pickup_gains[0] / SR
    jumps = []
    for force, decay in zip(pulse, seating):
        state *= pole * decay
        before = state.real - (gamma / omega) * state.imag
        momentum = impulse * force
        step = momentum / bank.mass_kg
        jumps.append(np.dot(momentum, before + .5 * step))
        state += step
    return math.fsum(jumps)
