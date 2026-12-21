"""Detached native playback check for one stationary normal patch."""

from dataclasses import dataclass, replace
from math import isclose

import numpy as np

from ..core.constants import SR
from ..physics.micro_opening import Measurement
from ..physics.graph.traction import channel_frame
from ..physics.modal_patch import Foundation, History, Mechanism, State
from ..physics.prefix_balance import Infeasible
from .modal_energy_native import _resistance
from .point_trial import Scene, _inventory, _verify
from .point_wrench import _member, _rotation, _side, point_pickup
from .rigid.pulse import _native_modes
from .shared_work import BankInput, Drive
from .native_nonlinear import Averaged, measure_nonlinear


@dataclass(frozen=True)
class Site:
    world: int
    shapes: tuple[int, int]
    refs: tuple[str, str]
    point_world_m: tuple[float, float, float]
    normal_a_to_b: tuple[float, float, float]
    law: Foundation

    @property
    def event(self):
        return self.world, tuple(sorted(self.shapes))


@dataclass(frozen=True)
class Candidate:
    history: History
    measurement: Averaged
    drives: dict
    audio: dict


def _vector(values):
    vector = np.asarray(values, dtype=float)
    if vector.shape != (3,) or not np.isfinite(vector).all():
        raise ValueError("Expected finite patch geometry")
    return vector


def _normal(scene, site):
    normal = _vector(site.normal_a_to_b)
    if not isclose(np.linalg.norm(normal), 1., rel_tol=1e-12):
        raise ValueError("Expected unit normal")
    return _rotation(scene.frame) @ normal


def _geometry(scene, site, members):
    normal = _normal(scene, site)
    position = scene.frame.point(_vector(site.point_world_m))
    axis = np.eye(3)[np.argmin(np.abs(normal))]
    frame = channel_frame(normal, axis)
    pickups = {}
    for shape, ref, sign in zip(site.shapes, site.refs, (-1., 1.),
                                strict=True):
        if scene.shape_members.get(shape) != _member(ref):
            raise ValueError("Unmatched patch member")
        key, port = _side(site.world, ref, members, {}, None)
        translation = point_pickup(position, *port)
        rotation = port[2]
        rows = np.vstack(((translation @ frame).T, (rotation @ frame).T))
        _validate_projection(rows[0])
        pickups[key] = sign * rows
    return pickups


def _validate_projection(row):
    if not np.isfinite(row).all() or not np.any(row):
        raise ValueError("Unresolved normal projection")


@dataclass(frozen=True)
class Prepared:
    site: Site
    basis: dict
    ports: dict

    @property
    def pickups(self):
        return {k: rows[0] for k, rows in self.ports.items()}

    def rest(self):
        return {k: np.zeros((2, len(c.bank.mass_kg)))
                for k, c in self.basis.items()}


def prepare(scene: Scene, site: Site):
    if scene.plan.events:
        raise ValueError("Concurrent events unsupported")
    basis, members = _inventory({site.world: scene})
    pickups = _geometry(scene, site, members)
    if len(pickups) != 2:
        raise ValueError("Patch requires independent banks")
    return Prepared(site, basis, pickups)


def _bank(compiled, state):
    bank = compiled.bank
    if np.shape(state) != (2, len(bank.mass_kg)):
        raise ValueError("Invalid opening dimensions")
    if np.iscomplexobj(state) or not np.isfinite(state).all():
        raise ValueError("Invalid opening motion")
    motion = np.ascontiguousarray(state, dtype=np.float64)
    return BankInput(_native_modes(bank), _resistance(bank), motion)


def _mechanism(prepared, initial, gap, step):
    rows = prepared.pickups
    k = prepared.site.law.stiffness
    x = gap + sum(row @ initial[b][0] for b, row in rows.items())
    movement = np.zeros((step.samples, 6))
    movement[:, 0] = (step.end_gap_m - gap) / step.samples
    opening = State((x, 0., 0., 0., 0., 0.), k)
    return Mechanism(prepared.site.event, prepared.ports, k,
                     movement=movement, opening=opening)


def _history(prepared, step, link, solved):
    trace = solved.traces[link.event]
    law = prepared.site.law
    if trace.peak_depth_m.max() * law.foundation_pa_m > law.max_pressure_pa:
        raise Infeasible("Local pressure exceeds measured bound")
    depth = -np.r_[link.opening.elastic_m[0], trace.elastic_m[:, 0]]
    force = trace.wrench[:, 0]
    if not step.impulse_ns and np.any(force):
        raise Infeasible("Quiet interval conflicts with patch compression")
    states = solved.measurement.terminal
    terminal = np.hstack([states[k] for k in prepared.pickups])
    return History(terminal, step.end_gap_m, force, depth,
                   trace.motion_j.sum(), trace)


def _drive(row, force):
    track = row[:, None] * force
    return Drive(track, np.zeros_like(track))


def _quiet(measurement):
    banks = tuple((k, replace(bank, sources=()))
                  for k, bank in measurement.banks)
    return measurement._replace(banks=banks)


def resolve(batch, prepared: Prepared, initial, gap_m, step: Measurement):
    """Prescribe movement once, retaining capture impulse as evidence."""
    if step.dt_s != 1 / SR or initial.keys() != prepared.basis.keys():
        raise ValueError("Expected playback grid and complete opening state")
    banks = {k: _bank(c, initial[k]) for k, c in prepared.basis.items()}
    link = _mechanism(prepared, initial, gap_m, step)
    solved = measure_nonlinear(batch, banks, {link.event: link}, step.samples)
    history = _history(prepared, step, link, solved)
    if not step.impulse_ns:
        return history, _quiet(solved.measurement), {}
    drives = {k: {link.event: _drive(row, history.force_n)}
              for k, row in prepared.pickups.items()}
    return history, solved.measurement, drives


def evaluate(batch, prepared: Prepared, initial, gap_m, step: Measurement):
    """Read the same accepted trajectory used for normal work."""
    history, result, drives = resolve(batch, prepared, initial, gap_m, step)
    opening = {k: np.ascontiguousarray(v, float) for k, v in initial.items()}
    audio = _verify(batch, prepared.basis, slice(0, step.samples),
                    drives, opening, result)
    return Candidate(history, result, drives, audio)
