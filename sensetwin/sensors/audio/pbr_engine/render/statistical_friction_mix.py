"""Window-bounded contact-state texture mixing and energy rebalancing."""
from __future__ import annotations

import math
import numpy as np
from scipy.ndimage import uniform_filter1d

from ..core.friction_stream import aggregate_pair
from .statistical_friction_activity import N_ON, P_ON, V_ON
from .statistical_friction_energy import radiated_pcm_energy


def render_contact_states(renderer, window, groups, pcm):
    raw, original = {}, {}
    for name, values in groups.items():
        sink = np.zeros_like(pcm)
        before = _texture_totals(renderer, values)
        for chunk in values:
            renderer.render_chunk(chunk, sink)
        raw[name] = sink
        after = _texture_totals(renderer, values)
        original[name] = {key: value - before.get(key, 0.0)
                          for key, value in after.items()}
    active, onsets, durations = membership(
        groups, window, renderer.sample_rate)
    weights = renderer.mixer.plan(active, onsets, durations, len(pcm),
                                  getattr(window, "absolute_start_sample", 0))
    mixed = sum(raw[name] * weights[name][:, None] for name in raw)
    scale = _energy_scale(raw, mixed, min(durations.values()))
    gains = {name: weights[name] * scale / _rms(raw[name]) for name in raw}
    gains = _cap_gains(renderer, groups, raw, gains, original)
    mixed = sum(raw[name] * gains[name][:, None] for name in raw)
    _cap_total(raw, mixed, gains)
    pcm[:] = mixed
    _rebalance_texture(renderer, groups, raw, gains, original,
                       renderer.sample_rate)
    renderer.audits.append({
        "chunk": "contact_states",
        "transition": renderer.mixer.last_transition,
        "transition_count": renderer.mixer.transition_count})


def source_groups(chunks):
    groups = {}
    for chunk in chunks:
        groups.setdefault(chunk.source_id, []).append(chunk)
    return groups


def _texture_totals(renderer, chunks):
    totals = {}
    for chunk in chunks:
        pair = tuple(aggregate_pair(chunk).pair)
        entry = renderer.energy.pairs.get(pair)
        if entry is not None:
            totals[pair] = entry.texture_j
    return totals


def membership(groups, window, sample_rate):
    active, onsets, durations = {}, {}, {}
    for name, chunks in groups.items():
        rows = tuple(row for chunk in chunks for row in chunk.rows
                     if _active_row(row))
        active[name] = bool(rows)
        if not rows:
            onsets[name] = durations[name] = 0.0
            continue
        first = min(rows, key=lambda row: row.start_s)
        onsets[name] = first.start_s * sample_rate
        durations[name] = (first.end_s - first.start_s) * sample_rate
    return active, onsets, durations


def _active_row(row):
    return (float(getattr(row, "power_w", 0.0) or 0.0) >= P_ON
            and float(getattr(row, "normal_load_n", 0.0) or 0.0) >= N_ON
            and float(getattr(row, "slip_speed_m_s", 0.0) or 0.0) >= V_ON)


def _rms(values):
    return max(1.e-15, float(np.sqrt(np.mean(values ** 2))))


def _energy_scale(raw, mixed, duration_samples):
    original = np.mean(sum(values ** 2 for values in raw.values()), axis=1)
    power = np.mean(mixed ** 2, axis=1)
    width = max(1, int(round(duration_samples)))
    original = uniform_filter1d(original, width, axis=0, mode="nearest")
    power = uniform_filter1d(power, width, axis=0, mode="nearest")
    scale = np.sqrt(np.divide(original, power, out=np.ones_like(original),
                              where=power > 1.e-30))
    return np.minimum(1.0, scale)


def _cap_gains(renderer, groups, raw, gains, original):
    for name, chunks in groups.items():
        pairs = {tuple(aggregate_pair(chunk).pair) for chunk in chunks}
        actual = radiated_pcm_energy(raw[name] * gains[name][:, None],
                                     renderer.sample_rate)
        remaining = sum(max(
            0.0, renderer.energy.pairs[pair].acoustic_allowance_j
            - renderer.energy.pairs[pair].texture_j
            + original[name].get(pair, 0.0)) for pair in pairs)
        if actual > remaining:
            gains[name] *= math.sqrt(remaining / actual)
    return gains


def _cap_total(raw, mixed, gains):
    source = sum(raw.values())
    original = float(np.sum(source ** 2))
    excess = float(np.sum(mixed ** 2)) - original
    factor = 1.0
    if excess > 0.0:
        factor = math.sqrt(max(0.0, 1.0 - excess / np.sum(mixed ** 2)))
    source_peak = float(np.max(np.abs(source)))
    mixed_peak = float(np.max(np.abs(mixed)))
    if mixed_peak > source_peak > 0.0:
        factor = min(factor, source_peak / mixed_peak)
    for name in gains:
        gains[name] *= factor
    mixed *= factor


def _rebalance_texture(renderer, groups, raw, gains, original, sample_rate):
    for name, chunks in groups.items():
        actual = radiated_pcm_energy(raw[name] * gains[name][:, None],
                                     sample_rate)
        for pair in {tuple(aggregate_pair(chunk).pair) for chunk in chunks}:
            entry = renderer.energy.pairs[pair]
            entry.texture_j += actual - original[name].get(pair, 0.0)
