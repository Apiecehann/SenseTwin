"""Compact free-field readout of prescribed, moving contact loads."""

from copy import copy
from dataclasses import dataclass
from math import floor

import numpy as np
from scipy.linalg import expm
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
        return self._grid(arrival, distance)

    def emitted(self, start):
        # Match frame assignment when seconds round just below a boundary.
        sample = self.sample
        if start - 1e-7 <= sample < start:
            sample = start
        return self._grid(sample, 1.)

    def _grid(self, arrival, distance):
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


def _operators(omega, decay, mass):
    # Advance [omega*q, velocity, force/(mass*SR)] over one held sample.
    system = np.zeros((len(mass), 3, 3))
    system[:, 0, 1] = omega / SR
    system[:, 1, 0] = -omega / SR
    system[:, 1, 1] = -2 * decay / SR
    system[:, 1, 2] = 1.
    return expm(system)[:, :2], _loss(system, mass, decay)


def _loss(system, mass, decay):
    # Bound phase and decay per quadrature interval by one.
    rate = np.max(np.abs(system), axis=(1, 2))
    levels = np.ceil(np.log2(rate)).astype(int)
    fraction = np.exp2(-levels)
    segment = system * fraction[:, None, None]
    nodes, weights = np.polynomial.legendre.leggauss(10)
    loss = np.zeros_like(system)
    for node, weight in zip(nodes, weights, strict=True):
        velocity = expm(segment * ((node + 1) / 2))[:, 1]
        loss += weight * np.einsum("mi,mj->mij", velocity, velocity)
    loss *= (mass * decay * fraction / SR)[:, None, None]
    # Add the second half's loss in the initial state coordinates.
    step = expm(segment)
    for level in range(levels.max(initial=0)):
        active = levels > level
        half = step[active]
        loss[active] += half.transpose(0, 2, 1) @ loss[active] @ half
        step[active] = half @ half
    return loss


class SourceBalance:
    """Independent energy accounting for joint unpropagated point loads."""

    def __init__(self, bank):
        self.omega = 2 * np.pi * np.asarray(bank.frequency_hz)
        self.mass = np.asarray(bank.mass_kg)
        decay = np.log(1000.) / np.asarray(bank.rt60_s)
        self.step, self.loss = _operators(self.omega, decay, self.mass)
        self.state = np.zeros((len(self.mass), 2))
        self.pending = np.zeros((0, len(self.mass)))
        self.stop = None
        self.blocks = []

    def trial(self):
        trial = copy(self)
        trial.blocks = self.blocks.copy()
        return trial

    def _stored(self):
        return .5 * float(self.mass @ (self.state**2).sum(axis=1))

    def _advance(self, drive):
        states = np.empty((*drive.shape, 3))
        states[:, :, 2] = drive / (self.mass * SR)
        current = self.state
        for state in states:
            state[:, :2] = current
            current = np.einsum("mij,mj->mi", self.step, state)
        self.state = current
        dq = np.diff(states[:, :, 0], axis=0, append=current[None, :, 0])
        work = np.sum(drive * (dq / self.omega))
        loss = np.einsum("tmi,mij,tmj->", states, self.loss, states)
        return float(work), float(loss)

    def observe(self, start, stop, loads):
        if self.stop not in (None, start) or stop <= start:
            raise ValueError("nonconsecutive source blocks")
        queue = [(0, self.pending)]
        for load in loads:
            offset, wave = load.emitted(start)
            queue.append((offset - start, wave))
        size = stop - start
        drive = _mix(queue, size, len(self.mass))
        opening = self._stored()
        work, loss = self._advance(drive[:size])
        closing = self._stored()
        self.blocks.append(dict(
            start=start, stop=stop, opening_j=opening, closing_j=closing,
            input_work_j=work, damping_j=loss,
            residual_j=opening + work - closing - loss,
        ))
        self.pending = drive[size:].copy()
        self.stop = stop
