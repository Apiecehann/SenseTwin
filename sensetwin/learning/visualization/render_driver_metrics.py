"""Scalar energy deltas for bounded streaming render windows."""
from __future__ import annotations


def window_energy(window, renderer, cursor) -> dict:
    energy = chunk_energy(window)
    source = getattr(renderer, "_stream_energy", energy)
    for name, value in source.items():
        previous = cursor.get(name, 0.0)
        energy[name] = energy.get(name, 0.0) + float(value) - previous
        cursor[name] = float(value)
    return energy


def chunk_energy(window) -> dict:
    energy = {}
    for chunk in getattr(window, "friction_chunks", ()):
        for name in ("energy_balance_residual_j", "radiated_energy_j"):
            energy[name] = energy.get(name, 0.0) + float(
                getattr(chunk, name, 0.0))
    return energy
