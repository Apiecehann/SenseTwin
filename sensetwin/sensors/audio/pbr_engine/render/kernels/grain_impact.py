"""Grain impact packet rendering."""
from __future__ import annotations

import math

import numpy as np

from ...core.constants import AIR_IMPEDANCE
from .grains import grain_response
from .modes import modal_kernel
from .phases import event_phases

def _grouped_impacts(events, samples, sr, grain_mass, clip_end):
    """Accumulate coincident packets sharing (sample, speed, tau) in joules."""
    grouped: dict[tuple[int, float, float | None], float] = {}
    for ev in events:
        if not (0.0 <= ev.time_s < clip_end) or ev.energy_j <= 0.0:
            continue
        index = min(samples - 1, int(round(ev.time_s * sr)))
        impact = ev.v_impact_m_s
        if impact is not None and math.isfinite(impact) and abs(impact) > 0.0:
            speed = abs(float(impact))
        else:
            speed = math.sqrt(2.0 * float(ev.energy_j) / grain_mass)
        tau_ov = None
        if ev.tau_c_s is not None and math.isfinite(ev.tau_c_s):
            if ev.tau_c_s > 0.0:
                tau_ov = float(ev.tau_c_s)
        key = (index, speed, tau_ov)
        grouped[key] = grouped.get(key, 0.0) + float(ev.energy_j)
    return grouped


def _packet_kernel(
    grain,
    wall,
    span,
    gauge,
    sr,
    speed,
    aspect,
    mass,
    tau_ov,
    grain_mass,
    panel_mass,
    transmission,
):
    """Unit response for one impact speed and contact time."""
    _, corner, freq, rt = grain_response(
        grain,
        wall,
        span,
        gauge,
        sr,
        speed,
        aspect,
        mass,
        tau_override=tau_ov,
    )
    # A finite contact footprint averages out shorter bending waves.
    weights = 1 / np.sqrt(1 + (freq / corner) ** 4)
    if panel_mass:
        # Asperity heights spread the loading front over sigma/v.
        rise_time = math.hypot(
            grain.surface_roughness_m,
            wall.surface_roughness_m,
        ) / speed
        weights /= np.sqrt(1.0 + (2 * math.pi * freq * rise_time) ** 2)
    kernel = modal_kernel(freq, rt, weights, sr)
    if panel_mass:
        # A finite panel accepts momentum into its flexural modes.
        modal_mass = panel_mass / 4
        transfer = 4 * grain_mass * modal_mass / (grain_mass + modal_mass) ** 2
        decay_time = np.average(rt, weights=weights ** 2) / math.log(1000.0)
        air_loss = -math.expm1(
            -AIR_IMPEDANCE * decay_time / (wall.density_kg_m3 * gauge)
        )
        boost = (1.0 - transmission) * transfer * air_loss
        kernel *= math.sqrt(1.0 + boost / transmission)
    return kernel


def grain_impacts(
    events,
    samples,
    sr,
    grain,
    wall,
    span,
    gauge,
    aspect,
    mic_gain,
    mass=None,
    *,
    panel_mass=None,
    phase_seed=None,
):
    """Render one arriving packet from its observed velocity and work."""
    impedance = math.sqrt(wall.youngs_pa * wall.density_kg_m3)
    mismatch = (impedance + AIR_IMPEDANCE) ** 2
    transmission = 4 * impedance * AIR_IMPEDANCE / mismatch
    gain = mic_gain * math.sqrt(AIR_IMPEDANCE * transmission / (4 * math.pi))
    result = np.zeros(samples)
    kernels = {}
    clip_end = samples / float(sr)
    grain_mass = mass
    if not grain_mass:
        radius = grain.grain_radius_m or 0.004
        grain_mass = 4 * math.pi * grain.density_kg_m3 * radius ** 3 / 3
    grouped = _grouped_impacts(events, samples, sr, grain_mass, clip_end)
    phases = (np.ones(len(grouped)) if phase_seed is None
              else event_phases(phase_seed, len(grouped)))
    for phase, ((index, speed, tau_ov), energy_j) in zip(
            phases, grouped.items()):
        key = (speed, tau_ov)
        if key not in kernels:
            kernels[key] = _packet_kernel(
                grain,
                wall,
                span,
                gauge,
                sr,
                speed,
                aspect,
                mass,
                tau_ov,
                grain_mass,
                panel_mass,
                transmission,
            )
        kernel = kernels[key][:samples - index]
        amplitude = phase * gain * math.sqrt(sr * energy_j)
        result[index:index + len(kernel)] += amplitude * kernel
    return result
