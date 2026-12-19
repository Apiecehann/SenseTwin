"""Detached native playback check for one stationary normal patch."""

from dataclasses import dataclass
from math import fsum, isclose

import numpy as np

from ..core.constants import SR
from ..physics.micro_opening import Measurement
from ..physics.modal_patch import Foundation, History, coupled
from ..physics.prefix_balance import Infeasible
from .modal_energy_native import _resistance
from .point_trial import Scene, _inventory, _verify
from .point_wrench import _member, _rotation, _side, point_pickup
from .rigid.pulse import _native_modes
from .shared_work import BankInput, Drive, measure_shared
from .shared_work import Measurement as Shared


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
    measurement: Shared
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
    pickups = {}
    for shape, ref, sign in zip(site.shapes, site.refs, (-1., 1.),
                                strict=True):
        if scene.shape_members.get(shape) != _member(ref):
            raise ValueError("Unmatched patch member")
        key, port = _side(site.world, ref, members, {}, None)
        row = sign * (point_pickup(position, *port) @ normal)
        _validate_projection(row)
        pickups[key] = row
    return pickups


def _validate_projection(row):
    if not np.isfinite(row).all() or not np.any(row):
        raise ValueError("Unresolved normal projection")


@dataclass(frozen=True)
class Prepared:
    site: Site
    basis: dict
    pickups: dict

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


def _replacement(prepared, banks, gap, step):
    rows = prepared.pickups
    modes = np.vstack([banks[k].modes for k in rows])
    initial = np.hstack([banks[k].initial for k in rows])
    pickup = np.concatenate(tuple(rows.values()))
    return coupled(prepared.site.law, modes, pickup, initial, gap, step)


def _drive(row, force):
    track = row[:, None] * force
    return Drive(track, np.zeros_like(track))


def _balance(history, prepared, measurement):
    actual = np.hstack([measurement.terminal[k] for k in prepared.pickups])
    if not np.allclose(actual, history.terminal, rtol=1e-10, atol=1e-15):
        raise Infeasible("Patch trajectory diverged from native motion")
    storage = history.storage_change(prepared.site.law)
    work = [w.normal_j for _, bank in measurement.banks
            for _, w in bank.sources]
    terms = [storage, -history.closing_work_j, *work]
    scale = fsum(map(abs, terms))
    if abs(fsum(terms)) > 1.e-10 * scale:
        raise Infeasible("Unbalanced patch work")


def resolve(batch, prepared: Prepared, initial, gap_m, step: Measurement):
    """Measure one replacement on all banks before any readout."""
    if step.dt_s != 1 / SR or initial.keys() != prepared.basis.keys():
        raise ValueError("Expected playback grid and complete opening state")
    banks = {k: _bank(c, initial[k]) for k, c in prepared.basis.items()}
    history = _replacement(prepared, banks, gap_m, step)
    event = prepared.site.event
    drives = {k: {event: _drive(row, history.force_n)}
              for k, row in prepared.pickups.items() if step.impulse_ns}
    result = measure_shared(batch, banks, drives, samples=step.samples,
                            sample_rate=SR)
    _balance(history, prepared, result)
    return history, result, drives


def evaluate(batch, prepared: Prepared, initial, gap_m, step: Measurement):
    """Replace the complete normal drive and replay from opening motion."""
    history, result, drives = resolve(batch, prepared, initial, gap_m, step)
    opening = {k: np.ascontiguousarray(v, float) for k, v in initial.items()}
    audio = _verify(batch, prepared.basis, slice(0, step.samples),
                    drives, opening, result)
    return Candidate(history, result, drives, audio)
