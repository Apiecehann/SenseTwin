"""Inspect detached Wipe substeps on a static horizontal support."""

from dataclasses import dataclass
from math import isfinite
from operator import index

import numpy as np


@dataclass(frozen=True)
class Step:
    tick: int
    dt_s: float
    before: np.ndarray
    after: np.ndarray
    contacts: object


@dataclass(frozen=True)
class Candidate:
    tick: int
    ordinal: int
    particle: int
    clearance_m: float
    delta_xy_m: tuple[float, float]
    edge_changes: tuple[tuple[int, float], ...]


@dataclass(frozen=True)
class Trace:
    dt_s: float
    frames: tuple[tuple[Candidate, ...], ...]

    def require_sealed_gap(self):
        raise ValueError("missing seal, gas state and volume history")

    def require_patch_work(self):
        raise ValueError(
            "missing solved local traction, slip and soft energy history"
        )


def _require(ok, reason):
    if not ok:
        raise ValueError(reason)


def _positions(values, shape):
    q = np.asarray(values, dtype=float)
    _require(q.shape == shape, "particle layout")
    _require(np.isfinite(q).all(), "particle data")
    return q


def _changes(rest, tets, p, before, after):
    incident = tets[np.any(tets == p, axis=1)]
    neighbors = np.setdiff1d(incident, [p])
    _require(neighbors.size > 0, "missing incident tetrahedra")

    def lengths(q):
        return np.linalg.norm(q[neighbors] - q[p], axis=1)

    initial = lengths(rest)
    _require(np.all(initial > 0), "collapsed rest edge")
    change = (lengths(after) - lengths(before)) / initial
    _require(np.isfinite(change).all(), "invalid strain change")
    return tuple(zip(neighbors.tolist(), change.tolist()))


def _candidate(mesh, step, i, p):
    rest, tets, radii = mesh
    c = step.contacts
    _require(0 <= p < len(rest), "need a particle contact")
    _require(np.array_equal(c.soft_contact_normal[i], [0, 0, 1]),
             "need upward normal")
    _require(np.array_equal(c.soft_contact_body_vel[i], [0, 0, 0]),
             "moving support")
    point = _positions(c.soft_contact_body_pos[i], (3,))
    gap = step.before[p, 2] - point[2] - radii[p]
    delta = step.after[p] - step.before[p]
    changes = _changes(rest, tets, p, step.before, step.after)
    return Candidate(step.tick, i, p, float(gap), tuple(delta[:2]), changes)


def _rows(c):
    count = index(c.soft_contact_count[0])
    _require(0 <= count <= index(c.soft_contact_max), "contact overflow")
    for name in ("shape", "particle", "body_pos", "body_vel", "normal"):
        _require(len(getattr(c, "soft_contact_" + name)) >= count,
                 "truncated contacts")
    return range(count)


def _frame(mesh, step, support):
    c = step.contacts
    return tuple(
        _candidate(mesh, step, i, index(c.soft_contact_particle[i]))
        for i in _rows(c) if index(c.soft_contact_shape[i]) == support
    )


def _mesh(model, rest, support):
    _require(0 <= support < len(model.shape_body), "unknown support")
    _require(model.shape_body[support] == -1, "need world support")
    radii = np.asarray(model.particle_radius, dtype=float)
    _require(radii.shape == (len(rest),), "particle radius layout")
    _require(np.all((radii > 0) & np.isfinite(radii)), "particle radius")
    tets = np.asarray(model.tet_indices)
    _require(tets.shape == (len(tets), 4), "tet layout")
    _require(tets.dtype.kind in "iu", "tet indices")
    _require(np.all((tets >= 0) & (tets < len(rest))), "tet range")
    return _positions(rest, (len(rest), 3)), tets, radii


def inspect_wipe(model, rest, support, ticks, dt_s, steps):
    """Use NumPy copies of public model, state and contact buffers."""
    _require(isfinite(dt_s) and dt_s > 0, "invalid substep")
    _require(ticks.step == 1 and len(ticks) > 0, "invalid tick range")
    mesh = _mesh(model, rest, index(support))
    previous = None
    frames = []
    for tick, step in zip(ticks, steps, strict=True):
        _require(step.tick == tick and step.dt_s == dt_s, "clock mismatch")
        before = _positions(step.before, mesh[0].shape)
        after = _positions(step.after, mesh[0].shape)
        _require(previous is None or np.array_equal(previous, before),
                 "discontinuous substep")
        sample = Step(tick, dt_s, before, after, step.contacts)
        frames.append(_frame(mesh, sample, support))
        previous = after
    return Trace(dt_s, tuple(frames))
