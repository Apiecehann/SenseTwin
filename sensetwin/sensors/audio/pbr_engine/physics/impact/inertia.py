"""Compression impulses at reciprocal modal contact points."""
from __future__ import annotations

from collections import defaultdict
import math

import numpy as np
from scipy.optimize import nnls


def pulse_masses(state):
    """Group generated approaches at a common instant before rebound."""
    result = [None] * len(state.events)
    if state.shared_motion or state.rail_punch:
        return result
    for indices in _generated_groups(state.events):
        _solve_group(state, indices, result)
    return result


def _generated_groups(events):
    groups = defaultdict(list)
    for index, event in enumerate(events):
        if event.measured_load is None:
            groups[event.time_s].append(index)
    return groups.values()


def _solve_group(state, indices, result):
    if len(indices) == 1:
        index, = indices
        result[index] = _single_mass(state, index)
        return
    masses = _coupled_masses(state, indices)
    for index, value in zip(indices, masses):
        result[index] = float(value)
    _isolated_survivor(state, indices, masses, result)


def _coupled_masses(state, indices):
    mass, speed = np.asarray([state.ev_kin[i][:2] for i in indices]).T
    inverse = np.diag(1. / mass) + _mobility(state.banks, indices)
    return _compression(inverse, speed) / speed


def _isolated_survivor(state, indices, masses, result):
    """Separating neighbors leave an isolated strike's model unchanged."""
    loaded = np.flatnonzero(masses)
    if len(loaded) == 1:
        index = indices[loaded[0]]
        result[index] = _single_mass(state, index)


def _mobility(banks, indices):
    result = np.zeros((len(indices), len(indices)))
    for bank in banks:
        rows = bank.per_event_pickup_gains[indices]
        result += (rows / bank.mass_kg) @ rows.T
    return result


def _compression(inverse, speed):
    """Minimize 1/2 J' A J - v' J subject to nonnegative impulses."""
    if np.any(speed <= 0):
        raise ValueError("Impact requires a positive approach speed")
    lower = np.linalg.cholesky(inverse)
    # A = L L'. Completing the square gives ||L' J - L^-1 v||^2.
    return nnls(lower.T, np.linalg.solve(lower, speed))[0]


def _single_mass(state, index):
    fixed = state.geom_a.is_static or state.geom_b.is_static
    if not fixed and not any(b.mass_normalized_drives for b in state.banks):
        return None
    ports = ((bank, bank.per_event_pickup_gains[index])
             for bank in state.banks)
    return compression_mass(state.ev_kin[index][0], ports)


def compression_mass(incident_mass, ports):
    """Inertia seen by a normal impulse at reciprocal modal ports."""
    mobility = math.fsum((row**2 / bank.mass_kg).sum()
                         for bank, row in ports)
    return 1. / (1. / incident_mass + mobility)
