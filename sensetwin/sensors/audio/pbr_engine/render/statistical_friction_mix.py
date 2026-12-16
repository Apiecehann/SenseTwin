"""Window-bounded contact-state texture mixing and energy rebalancing."""
from __future__ import annotations

import math
import numpy as np
from scipy.ndimage import uniform_filter1d

from ..core.friction_stream import aggregate_pair
from .statistical_friction_activity import N_ON, P_ON, V_ON
from .statistical_friction_energy import radiated_pcm_energy


def render_contact_states(renderer, window, groups, pcm):
    active, onsets, durations, power = membership(
        groups, window, renderer.sample_rate)
    cutoff = _contact_cutoff(durations, window, renderer.sample_rate)
    raw, reference = _render_sources(renderer, groups, pcm, cutoff)
    weights = renderer.mixer.plan(active, onsets, durations, len(pcm),
                                  getattr(window, "absolute_start_sample", 0),
                                  power)
    weights = {name: weights.get(name, np.zeros(len(pcm))) for name in raw}
    gains = _scaled_gains(renderer, groups, raw, reference, weights, durations,
                          window)
    budget = _remaining_allowance(renderer, groups)
    mixed = sum(raw[name] * gains[name][:, None] for name in raw)
    first, stop = window.start_sample, window.stop_sample
    _commit_window(renderer, groups, raw, mixed, gains, durations, budget,
                   first, stop, pcm)
    renderer.audits.append({
        "chunk": "contact_states",
        "transition": renderer.mixer.last_transition,
        "transition_count": renderer.mixer.transition_count})


def _contact_cutoff(durations, window, sample_rate):
    spans = [value / sample_rate for value in durations.values()
             if value > 0.0]
    span = max(spans) if spans else (
        window.stop_sample - window.start_sample) / sample_rate
    return 1.0 / max(span, 1.0 / sample_rate)


def _render_sources(renderer, groups, pcm, cutoff):
    raw = {}
    reference = np.zeros_like(pcm)
    for name, values in groups.items():
        sink = np.zeros_like(pcm)
        for chunk in values:
            renderer.render_chunk(chunk, sink)
        reference += sink ** 2
        sink -= np.mean(sink, axis=0, keepdims=True)
        renderer.mixer.highpass_state.pop(name, None)
        raw[name] = renderer.mixer.highpass(name, sink, cutoff)
    return raw, reference


def _scaled_gains(renderer, groups, raw, reference, weights, durations,
                  window):
    mixed = sum(raw[name] * weights[name][:, None] for name in raw)
    scale = _energy_scale(reference, mixed, min(durations.values()))
    scale = np.minimum(scale, renderer.mixer.scale_peak)
    progress = np.linspace(0.0, 1.0, len(scale))
    scale = (renderer.mixer.scale_tail
             + (scale - renderer.mixer.scale_tail) * progress)
    renderer.mixer.scale_tail = float(scale[-1])
    renderer.mixer.scale_peak = max(renderer.mixer.scale_peak,
                                    float(np.max(scale)))
    norms = {name: renderer.mixer.normalization(name) for name in raw}
    gains = {name: weights[name] * scale / norms[name] for name in raw}
    gains = _cap_gains(renderer, groups, raw, gains, window.start_sample,
                       window.stop_sample)
    return gains


def _commit_window(renderer, groups, raw, mixed, gains, durations, budget,
                   first, stop, pcm):
    _cap_total(raw, mixed, gains, first, stop, budget, renderer.sample_rate)
    mixed = sum(raw[name] * gains[name][:, None] for name in raw)
    renderer.mixer.join_window(mixed[first:stop],
                               min(durations.values()))
    pcm[:] = mixed
    actual = radiated_pcm_energy(mixed[first:stop], renderer.sample_rate)
    renderer.mixer.total_radiated += actual
    _rebalance_texture(renderer, groups, raw, gains, first, stop,
                       renderer.sample_rate)
    _observe_sources(renderer, raw, first, stop)


def _observe_sources(renderer, raw, first, stop):
    for name in raw:
        renderer.mixer.observe(name, raw[name][first:stop])


def source_groups(chunks):
    groups = {}
    for chunk in chunks:
        groups.setdefault(chunk.source_id, []).append(chunk)
    return groups


def membership(groups, window, sample_rate):
    active, onsets, durations, power = {}, {}, {}, {}
    for name, chunks in groups.items():
        rows = tuple(row for chunk in chunks for row in chunk.rows
                     if _active_row(row))
        active[name] = bool(rows)
        power[name] = sum(max(0.0, float(row.power_w))
                          * max(0.0, float(row.end_s - row.start_s))
                          for row in rows)
        if not rows:
            onsets[name] = durations[name] = 0.0
            continue
        first = min(rows, key=lambda row: row.start_s)
        onsets[name] = first.start_s * sample_rate
        durations[name] = (first.end_s - first.start_s) * sample_rate
    return active, onsets, durations, power


def _active_row(row):
    return (float(getattr(row, "power_w", 0.0) or 0.0) >= P_ON
            and float(getattr(row, "normal_load_n", 0.0) or 0.0) >= N_ON
            and float(getattr(row, "slip_speed_m_s", 0.0) or 0.0) >= V_ON)


def _energy_scale(reference, mixed, duration_samples):
    original = np.mean(reference, axis=1)
    power = np.mean(mixed ** 2, axis=1)
    width = max(1, int(round(duration_samples)))
    original = uniform_filter1d(original, width, axis=0, mode="nearest")
    power = uniform_filter1d(power, width, axis=0, mode="nearest")
    original = np.maximum(original, 0.0)
    power = np.maximum(power, 0.0)
    return np.sqrt(np.divide(original, power, out=np.ones_like(original),
                             where=power > 1.e-30))


def _cap_gains(renderer, groups, raw, gains, first, stop):
    for name, chunks in groups.items():
        pairs = {tuple(aggregate_pair(chunk).pair) for chunk in chunks}
        values = raw[name][first:stop] * gains[name][first:stop, None]
        actual = radiated_pcm_energy(values, renderer.sample_rate)
        remaining = sum(max(
            0.0, renderer.energy.pairs[pair].acoustic_allowance_j
            - renderer.mixer.radiated_sum.get(name, 0.0)) for pair in pairs)
        if actual > remaining:
            gains[name] *= math.sqrt(remaining / actual)
    return gains


def _remaining_allowance(renderer, groups):
    funded = sum(entry.acoustic_allowance_j
                 for entry in renderer.energy.pairs.values())
    renderer.mixer.total_allowance = funded
    return max(0.0, funded - renderer.mixer.total_radiated)


def _cap_total(raw, mixed, gains, first, stop, budget, sample_rate):
    core = mixed[first:stop]
    actual = radiated_pcm_energy(core, sample_rate)
    factor = 1.0
    if actual > budget:
        factor = math.sqrt(budget / actual)
    for name in gains:
        gains[name] *= factor
    mixed *= factor


def _rebalance_texture(renderer, groups, raw, gains, first, stop, sample_rate):
    for name, chunks in groups.items():
        values = raw[name][first:stop] * gains[name][first:stop, None]
        actual = radiated_pcm_energy(values, sample_rate)
        renderer.mixer.radiated_sum[name] = (
            renderer.mixer.radiated_sum.get(name, 0.0) + actual)
        for pair in {tuple(aggregate_pair(chunk).pair) for chunk in chunks}:
            entry = renderer.energy.pairs[pair]
            entry.texture_j = renderer.mixer.radiated_sum[name]
