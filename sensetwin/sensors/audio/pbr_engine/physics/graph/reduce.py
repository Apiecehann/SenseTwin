"""Rank-revealing constraint reduction and the assembled eigenproblem."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


from ...core.constants import AUDIO_BAND_HZ
from .numeric import run


@dataclass(frozen=True)
class Nullspace:
    """The nullspace of a constraint matrix and its numerical quality."""

    N: np.ndarray
    rank: int
    singular_values: np.ndarray
    residual: float


@dataclass(frozen=True)
class Modes:
    """Mass-normalized assembled modes in component coordinates."""

    frequency_hz: np.ndarray
    vectors: np.ndarray
    omega2: np.ndarray


def nullspace(matrix: np.ndarray, tol: float | None = None) -> Nullspace:
    """Return a full right nullspace including unconstrained coordinates."""
    matrix = np.asarray(matrix, dtype=float)
    if matrix.ndim != 2:
        raise ValueError("Constraint matrix must be two-dimensional")
    m, n = matrix.shape
    if not matrix.size:
        return Nullspace(np.eye(n), 0, np.zeros(0), 0.0)
    start = 2 + min(m, n)
    data = run(500, [m, n, tol is not None, tol or 0], start + n*n, matrix)
    rank = int(data[0])
    basis = data[start:start+n*(n-rank)].reshape(n, n-rank)
    return Nullspace(basis, rank, data[2:start], float(data[1]))


def solve_modes(M: np.ndarray, K: np.ndarray, N: np.ndarray) -> Modes:
    """Solve the reduced eigenproblem, rejecting numerical zero modes."""
    n, k = N.shape
    if M.shape != (n, n) or K.shape != (n, n):
        raise ValueError("Invalid assembled matrix dimensions")
    if not k:
        return Modes(np.zeros(0), np.zeros((n, 0)), np.zeros(0))
    data = run(501, [n, k], 1 + (n+2)*k, M, K, N)
    return _unpack_modes(data, n)


def _unpack_modes(data, n):
    count = int(data[0])
    if count == -1:
        raise ValueError("Assembled eigenproblem is not positive definite")
    if count == -2:
        raise ValueError("Assembled system has a negative eigenvalue")
    start = 1 + 2*count
    vectors = data[start:start+n*count].reshape(n, count)
    return Modes(data[1+count:start], vectors, data[1:1+count])


def keep_in_band(frequencies: np.ndarray,
                 max_modes: int | None = None) -> np.ndarray:
    """Boolean mask of modes inside the audio band and the mode cap."""
    n = frequencies.size
    if not n:
        return np.empty_like(frequencies, dtype=bool)
    cap = n if max_modes is None else max_modes
    mask = run(502, [cap, AUDIO_BAND_HZ], n, frequencies)
    return mask.astype(bool).reshape(frequencies.shape)
