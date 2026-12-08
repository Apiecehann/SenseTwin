"""Rank-revealing constraint reduction and the assembled eigenproblem."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import eigh

from ...core.constants import AUDIO_BAND_HZ, PI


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


def _canonical_columns(vectors: np.ndarray) -> np.ndarray:
    out = np.array(vectors, dtype=float, copy=True)
    for column in range(out.shape[1]):
        index = int(np.argmax(np.abs(out[:, column])))
        if out[index, column] < 0.0:
            out[:, column] *= -1.0
    return out


def nullspace(matrix: np.ndarray, tol: float | None = None) -> Nullspace:
    """Return the right nullspace of ``matrix`` with a relative tolerance."""
    matrix = np.asarray(matrix, dtype=float)
    if matrix.ndim != 2:
        raise ValueError("Constraint matrix must be two-dimensional")
    rows, columns = matrix.shape
    if rows == 0:
        return Nullspace(np.eye(columns), 0, np.zeros(0), 0.0)
    _, singular, vh = np.linalg.svd(matrix, full_matrices=True)
    largest = float(singular[0]) if singular.size else 0.0
    if tol is None:
        tol = (max(rows, columns) * np.finfo(float).eps
               * max(largest, np.finfo(float).tiny))
    rank = int(np.sum(singular > tol))
    N = _canonical_columns(vh[rank:].T)
    scale = max(float(np.linalg.norm(matrix)), np.finfo(float).tiny)
    residual = float(np.linalg.norm(matrix @ N) / scale) if N.size else 0.0
    return Nullspace(N, rank, singular, residual)


def solve_modes(M: np.ndarray, K: np.ndarray, N: np.ndarray) -> Modes:
    """Solve the reduced symmetric eigenproblem in the nullspace."""
    reduced_M = N.T @ M @ N
    reduced_K = N.T @ K @ N
    reduced_M = 0.5 * (reduced_M + reduced_M.T)
    reduced_K = 0.5 * (reduced_K + reduced_K.T)
    if reduced_M.size == 0:
        return Modes(np.zeros(0), np.zeros((M.shape[0], 0)), np.zeros(0))
    try:
        values, vectors = eigh(reduced_K, reduced_M)
    except np.linalg.LinAlgError as error:
        raise ValueError(
            f"Assembled eigenproblem is not positive definite: {error}"
        ) from error
    floor = -1.0e-9 * max(float(np.max(np.abs(values))), 1.0)
    if np.any(values < floor):
        raise ValueError("Assembled system has a negative eigenvalue")
    values = np.maximum(values, 0.0)
    frequencies = np.sqrt(values) / (2.0 * PI)
    order = np.lexsort((np.arange(len(frequencies)), frequencies))
    vectors = _canonical_columns(vectors[:, order])
    return Modes(frequencies[order], N @ vectors, values[order])


def keep_in_band(frequencies: np.ndarray,
                 max_modes: int | None = None) -> np.ndarray:
    """Boolean mask of modes inside the audio band and the mode cap."""
    keep = (frequencies > 0.0) & (frequencies <= AUDIO_BAND_HZ)
    if max_modes is not None and np.count_nonzero(keep) > max_modes:
        indices = np.flatnonzero(keep)[:max_modes]
        keep = np.zeros_like(keep)
        keep[indices] = True
    return keep
