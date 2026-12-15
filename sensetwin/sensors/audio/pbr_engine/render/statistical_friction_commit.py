"""Bounded microphone projection and energy-capped statistical PCM commit."""
from __future__ import annotations

import math
import numpy as np

from .statistical_friction_energy import radiated_pcm_energy
from .statistical_friction_texture import microphone_phase


def commit_pressure(pcm, start, pressure, positions, listeners, state,
                    sample_rate, origin, entry):
    """Commit PCM without exceeding the pair's remaining acoustic allowance."""
    if listeners:
        values = np.stack(tuple(_phased_pressure(
            state, start, pressure, positions, listener, sample_rate, origin)
            for listener in listeners))
    else:
        values = pressure[None, :]
    energy = radiated_pcm_energy(values.T, sample_rate)
    budget = max(0.0, entry.acoustic_allowance_j - entry.texture_j)
    scale, energy = _capped_scale(energy, budget, entry)
    pcm[start:start + len(pressure)] += scale * values.T
    return energy


def _capped_scale(energy, budget, entry):
    if energy <= 0.0 or energy <= budget:
        return 1.0, energy
    entry.energy_scale_caps += 1
    return math.sqrt(budget / energy), budget


def _phased_pressure(state, start, pressure, positions, listener, sr, origin):
    history = state.get("pressure_history", np.empty(0))
    sources = state.get("position_history", np.empty((0, 3)))
    if state.get("pressure_stop") != start + origin:
        history = np.empty(0)
        sources = np.empty((0, 3))
    values = np.concatenate((history, pressure))
    positions = np.concatenate((sources, positions))
    phased = microphone_phase(
        values, start - len(history), positions,
        listener, sr, origin_sample=origin)
    return phased[len(history):]
