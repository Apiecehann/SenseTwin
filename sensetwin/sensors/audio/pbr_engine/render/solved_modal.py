"""Compact free-field readout of prescribed, moving contact loads."""

from copy import copy
from dataclasses import dataclass
from math import floor

import numpy as np
from scipy.spatial.transform import Rotation

from ..core.constants import C_AIR, SR
from .modal_window import ModalWindow


class SurfaceTrace:
    """Local reciprocal xyz traces on a fixed set of planar ports."""

    def __init__(self, assembly, refs):
        ports = {f"{e.id}.{p.id}": p for e in assembly.spec.elements
                 for p in e.ports}
        self.xy = np.array([ports[r].position[:2] for r in refs])
        self.maps = np.stack([assembly.port_vectors[r]
                              @ assembly.port_vector_frames[r].T
                              for r in refs])

    def at(self, point_m, orientation):
        delta = self.xy - point_m[:2]
        d2 = np.einsum("ij,ij->i", delta, delta)
        weights = 1. / np.maximum(d2, 1e-24)**2
        trace = np.einsum("i,ijk->jk", weights / weights.sum(), self.maps)
        return trace @ Rotation.from_quat(orientation).as_matrix().T


@dataclass(frozen=True)
class PointLoad:
    sample: float
    position_m: tuple
    generalized: np.ndarray
    profile: np.ndarray

    def propagated(self, listener):
        distance = float(np.linalg.norm(np.subtract(listener,
                                                    self.position_m)))
        if not 0 < distance < np.inf:
            raise ValueError("invalid contact distance")
        arrival = self.sample + distance * SR / C_AIR
        first = floor(arrival)
        fraction = arrival - first
        weights = np.convolve(self.profile, (1 - fraction, fraction))
        return first, weights[:, None] * (self.generalized / distance)


def _changes(active, origin, previous):
    new = np.any(active[1:] != active[:-1], axis=1)
    indices = np.flatnonzero(np.r_[True, new])
    for i in indices:
        load = active[i]
        if not np.array_equal(load, previous):
            yield (origin + int(i)) / SR, load
        previous = load


def _mix(buffers, size, width):
    limit = max([size, *(i + len(b) for i, b in buffers)])
    result = np.zeros((limit, width))
    for first, wave in buffers:
        if first < 0:
            raise ValueError("late point load")
        result[first:first + len(wave)] += wave
    return result


class SolvedReceiver:
    """One linear stem. Filter each point at its own distance exactly once."""

    def __init__(self, bank, listener):
        self.width = len(bank.frequency_hz)
        self.window = ModalWindow(bank, np.eye(self.width))
        self.listener = listener
        self.pending = np.zeros((0, self.width))

    def trial(self):
        result = copy(self)
        result.window = copy(self.window)
        return result

    def observe(self, start, stop, loads):
        opening = self.window.checkpoint()
        if opening.stop and start != opening.stop:
            raise ValueError("nonconsecutive contact observations")
        queue = [(0, self.pending)]
        for load in loads:
            offset, wave = load.propagated(self.listener)
            queue.append((offset - start, wave))
        size = stop - start
        drive = _mix(queue, size, self.width)
        previous = opening.force or (0.,) * self.width
        changes = _changes(drive[:size], start, previous)
        pressure = self.window.observe(start, stop, changes)
        self.pending = drive[size:].copy()
        return pressure
