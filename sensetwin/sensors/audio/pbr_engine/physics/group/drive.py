"""The passivity bound on a group plan's event drive.

An event may not deposit more modal kinetic energy than the strike credits.
The impact plan states that bound for its two banks; a group states its own
bank, so the bound is restated here over every group of the plan: one event
is bounded by the mobility of all groups it drives, and simultaneous events
are bounded together as one coherent cluster because their impulses can add
inside a mode.

The bound never invents a scale: it only lowers a drive that would exceed
the energy the contact was given.
"""
from __future__ import annotations

import math

import numpy as np

_TOLERANCE = 1.0 + 1.0e-12
_SAMPLE_RATE = 48000.0


def bounded_pickups(pickups, masses, contacts):
    """Scale a plan's pickup rows so its modal energy stays within budget.

    ``pickups`` maps a group id to its ``(events x modes)`` rows and
    ``masses`` to the group bank's modal masses. An event that is already
    within budget keeps its own array, so an unmodified plan is returned by
    identity rather than copied.
    """
    scales = _event_scales(pickups, masses, contacts)
    if np.all(scales == 1.0):
        return dict(pickups)
    return {name: rows * scales[:, None] for name, rows in pickups.items()}


def _event_scales(pickups, masses, contacts) -> np.ndarray:
    count = len(contacts)
    scales = np.ones(count)
    for index in _internal(contacts):
        scales[index] = _single_scale(pickups, masses, index,
                                      contacts[index])
    for cluster in _clusters(contacts):
        factor = _cluster_scale(pickups, masses, contacts, cluster,
                                scales)
        scales[cluster] *= factor
    return scales


def _internal(contacts):
    return (i for i, c in enumerate(contacts)
            if getattr(c, "measured_load", None) is None)


def _mobility(pickups, masses, index: int) -> float:
    total = 0.0
    for name, rows in pickups.items():
        mass = masses[name]
        if rows.shape[1] == 0:
            continue
        total += float(np.sum(rows[index] ** 2 / mass))
    return total


def _single_scale(pickups, masses, index: int, contact) -> float:
    mass = float(contact.mass_eff_kg)
    mobility = _mobility(pickups, masses, index)
    if mass <= 0.0 or mobility <= 0.0:
        return 1.0
    budget = 1.0 / (4.0 * mass)
    return (math.sqrt(budget / mobility)
            if mobility > budget * _TOLERANCE else 1.0)


def _clusters(contacts):
    """The events that share one 48 kHz sample, as index lists."""
    found: dict[int, list[int]] = {}
    for index in _internal(contacts):
        found.setdefault(_sample(contacts[index]), []).append(index)
    return [indices for indices in found.values() if len(indices) > 1]


def _sample(contact) -> int:
    return int(math.floor(float(contact.time_s) * _SAMPLE_RATE))


def _cluster_scale(pickups, masses, contacts, indices, scales) -> float:
    energy_in = sum(_event_energy(contacts[index], index)
                    for index in indices)
    if energy_in <= 0.0:
        return 1.0
    kinetic = _cluster_kinetic(pickups, masses, contacts, indices, scales)
    if kinetic <= energy_in * _TOLERANCE:
        return 1.0
    return math.sqrt(energy_in / kinetic)


def _event_energy(contact, index: int) -> float:
    mass = float(contact.mass_eff_kg)
    speed = float(contact.velocity_m_s)
    return 0.5 * mass * speed * speed


def _cluster_kinetic(pickups, masses, contacts, indices, scales) -> float:
    impulses = np.array([
        float(contacts[index].mass_eff_kg)
        * float(contacts[index].velocity_m_s) * scales[index]
        for index in indices
    ])
    total = 0.0
    for name, rows in pickups.items():
        mass = masses[name]
        if rows.shape[1] == 0:
            continue
        weighted = (impulses[:, None] * rows[indices]).sum(axis=0)
        total += float(np.sum(weighted ** 2 / mass))
    return 2.0 * total
