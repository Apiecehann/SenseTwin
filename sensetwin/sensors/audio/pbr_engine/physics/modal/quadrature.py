"""Weighted quadrature inner products shared by modal assemblies."""
from __future__ import annotations


def weighted_inner(a, b, weights):
    """Return ``a.T @ diag(weights) @ b`` for a 1-D weight vector."""
    return a.T @ (weights[:, None] * b)
