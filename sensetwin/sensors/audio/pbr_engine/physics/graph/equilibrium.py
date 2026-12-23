"""Affine reference and dual reactions for reduced structural motion."""

from dataclasses import dataclass

import numpy as np

from ..string_mesh import require
from .mount_rows import SupportTrace
from .prescribed import advance, response, support_wrenches
from .reduce import nullspace


@dataclass(frozen=True)
class StructuralReference:
    owners: tuple[tuple[str, str], ...]
    constraints: np.ndarray
    targets: np.ndarray
    basis: np.ndarray
    equilibrium: np.ndarray
    modes: np.ndarray
    reactions: np.ndarray
    preload: np.ndarray
    supports: tuple[SupportTrace, ...]
    mass: np.ndarray
    stiffness: np.ndarray
    damping: np.ndarray
    rigid: np.ndarray

    @property
    def motion_modes(self):
        """Modal state order is oscillatory followed by free motion."""
        if not self.rigid.size:
            return self.modes
        return np.column_stack((self.modes, self.rigid))

    def response(self, displacement, velocity, applied, drives=None):
        """Evaluate one stage with modal state and component forces.

        Each connected prescribed anchor id requires three rows of
        displacement, velocity and acceleration in assembly coordinates,
        with xyz translation followed by xyz rotation (SI units).
        """
        return response(self, displacement, velocity, applied, drives)

    def advance(self, displacement, velocity, applied, drives, dt):
        """Step modal state with applied force and drives at the midpoint."""
        return advance(self, displacement, velocity, applied, drives, dt)

    def wrenches(self, residual=None, displacement=None, velocity=None):
        """Load on each anchor from absolute component coordinates.

        Residual is applied minus inertial, elastic and damping forces
        including support bias and excluding ideal constraint forces.
        Omitting arguments evaluates the stationary reference.
        """
        q = self.equilibrium if displacement is None else displacement
        v = np.zeros_like(q) if velocity is None else velocity
        f = self._stationary_load(residual)
        return support_wrenches(self, f, q, v, {})

    def _stationary_load(self, residual):
        require(not any(s.driven for s in self.supports),
                "moving supports require a prescribed response")
        return self.preload if residual is None else residual


def _inverse(matrix, rank):
    """Use exactly the numerical rank selected for dynamic reduction."""
    if not rank:
        return np.zeros(matrix.T.shape)
    left, values, right = np.linalg.svd(matrix, full_matrices=False)
    return (right[:rank].T / values[:rank]) @ left[:, :rank].T


def _loads(supports, size):
    targets = []
    load = np.zeros(size)
    for trace in supports:
        if trace.fixed:
            targets.extend(trace.target)
        else:
            load += trace.stiffness * (trace.rows.T @ trace.target)
    return np.asarray(targets), load


def _balance(K, basis, initial, load):
    if not initial.any() and not load.any():
        return initial, load
    reduced = basis.T @ K @ basis
    rhs = basis.T @ (load - K @ initial)
    shift = np.linalg.lstsq(reduced, rhs, rcond=None)[0]
    q = initial + basis @ shift
    residual = load - K @ q
    scale = np.linalg.norm(load) + np.linalg.norm(K) * np.linalg.norm(q)
    require(np.linalg.norm(basis.T @ residual) <= 1e-9 * scale,
            "unbalanced stationary reference")
    return q, residual


def _reference(junction, K, matrix, reduction):
    supports = tuple(junction.supports)
    target, load = _loads(supports, len(K))
    start = len(matrix) - len(target)
    targets = np.pad(target, (start, 0))
    inverse = np.zeros((len(K), 0))
    if len(target):
        inverse = _inverse(matrix, reduction.rank)[:, start:]
    initial = inverse @ target
    require(np.allclose(matrix @ initial, targets, atol=1e-12, rtol=1e-10),
            "inconsistent constraint offsets")
    basis = reduction.N
    q, residual = _balance(K, basis, initial, load)
    reactions = inverse.T.copy()
    return matrix, targets, basis, q, reactions, residual, supports


def reduce_structure(junction, K):
    rows = junction.rows
    matrix = np.vstack(rows) if rows else np.zeros((0, len(K)))
    reduction = nullspace(matrix)
    return reduction, _reference(junction, K, matrix, reduction)


def freeze_reference(components, reference, modes, mass, K, damping,
                     rigid=None):
    if rigid is None:
        rigid = np.empty((len(K), 0))
    matrix, target, basis, q, reactions, preload, supports = reference
    owners = tuple((part.element_id, label) for part in components
                   for label in part.labels)
    for array in (matrix, target, basis, q, modes, reactions, preload,
                  mass, K, damping, rigid):
        array.setflags(write=False)
    return StructuralReference(owners, matrix, target, basis, q, modes,
                               reactions, preload, supports,
                               mass, K, damping, rigid)
