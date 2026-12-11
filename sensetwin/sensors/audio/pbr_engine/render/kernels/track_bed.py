"""Coherent bed and chute radiation for resolved grain tracks."""
from __future__ import annotations

import math

import numpy as np

from ...core.constants import AIR_IMPEDANCE
from ...material.si.catalog import resolve_si_material
from ...physics.modal.plate import plate_work_fraction
from .grains import grain_response
from .modes import band_filter
from .statistical import statistical_sum

def _upstream_panel(obs, props):
    part = "funnel" if obs.granular_submode == "fine_funnel" else "cup"
    return props[part+"_span_m"], props[part+"_gauge_m"]


def _bed_panel(obs, props, index, digging):
    """Panel span and gauge for one bed source."""
    if digging:
        return props["tool_span_m"], props["tool_gauge_m"]
    if index == 1:
        return _upstream_panel(obs, props)
    return props["receiver_span_m"], obs.vessel_floor_thickness_m


def _is_stratified(obs, index, radius):
    fine = index == 1 and obs.granular_submode == "fine_funnel"
    pour = index == 0 and obs.granular_submode == "mineral_pour"
    return fine or (pour and radius < 0.003)


def _stratified_texture(obs, props, power, index, grain, rng, sr):
    """Stratify real arrivals within each integrated count."""
    rate = obs.grain_rate_hz_48k
    phase = np.cumsum(rate) / sr
    if index == 0:
        # Loose grains cover the compact bed; the return path grows with
        # landed volume.
        span = props["receiver_span_m"]
        area = math.pi * span * min(span, props["cup_span_m"]) / 4
        cover = phase * obs.grain_mass_kg / (0.64 * grain.density_kg_m3 * area)
        depth = max(props["bed_depth_m"], props["cup_span_m"] / 2)
        penetration = math.sqrt(grain.grain_radius_m * depth)
        power = power * np.exp(-cover / penetration)
    marks = np.arange(math.ceil(phase[-1]))
    at = np.searchsorted(phase, marks + rng.random(len(marks)), side="right")
    at = at[at < len(rate)]
    signs = np.random.default_rng(obs.seed + 2).standard_normal(len(at))
    weights = signs * np.sqrt(sr / rate[at])
    texture = np.bincount(at, weights=weights, minlength=len(rate))
    return texture, power


def _bed_track(obs, props, grain, surface, power, length, thickness,
               speed, index, digging, sr, mic_gain):
    """One coherent bed source on its panel."""
    _, corner, _, _ = grain_response(
        grain,
        surface,
        length,
        thickness,
        sr,
        speed,
        1.0,
        obs.grain_mass_kg,
    )
    buried = index == 0 and not digging
    cushion = 1.0
    if buried:
        gauge = max(thickness, 2 * grain.grain_radius_m)
        cushion = 1.0 + props["bed_depth_m"] / gauge
    flex = thickness * surface.wave_speed_m_s / math.sqrt(
        12 * (1 - surface.poisson ** 2)
    )
    fundamental = math.pi * flex / length ** 2
    center = min(0.28 * sr, math.sqrt(corner * fundamental) / cushion ** 0.25)
    loss = 1.0 - math.exp(
        -math.pi * (surface.loss_factor_eta + grain.loss_factor_eta)
    )
    efficiency = plate_work_fraction(surface, thickness, obs.contact_kd or 0.0)
    efficiency = efficiency * loss / cushion
    rng = np.random.default_rng(obs.seed + index)
    if _is_stratified(obs, index, grain.grain_radius_m):
        texture, power = _stratified_texture(
            obs,
            props,
            power,
            index,
            grain,
            rng,
            sr,
        )
    else:
        texture = rng.standard_normal(obs.n_samples)
    gain = mic_gain * math.sqrt(AIR_IMPEDANCE * efficiency / (4 * math.pi))
    band = (0.28 * center, 1.4 * center)
    return gain * band_filter(np.sqrt(power) * texture, band, sr)


def _bed_sources(obs, props, grain, wall, cup, tool):
    fine = obs.granular_submode == "fine_funnel"
    upstream = resolve_si_material(props["funnel_material"]) if fine else cup
    digging = obs.granular_submode in {"scoop", "rake"}
    tool_surface = tool if digging else wall
    speed = math.sqrt(2*9.81*grain.grain_radius_m)
    sources = ((obs.power_w_48k, tool_surface),
               (obs.aux_power_w_48k, upstream))
    return sources, speed, digging


def _bed_source_track(obs, props, grain, source, index, speed, digging,
                      sr, mic_gain):
    power, surface = source
    if not np.any(power):
        return None
    length, thickness = _bed_panel(obs, props, index, digging)
    return _bed_track(
        obs, props, grain, surface, power, length, thickness, speed,
        index, digging, sr, mic_gain)


def _bed_tracks(obs, props, grain, wall, cup, tool, sr, mic_gain):
    """Independent bed and chute radiation driven by delivered power."""
    sources, speed, digging = _bed_sources(
        obs, props, grain, wall, cup, tool)
    tracks = (
        _bed_source_track(
            obs, props, grain, source, index, speed, digging, sr, mic_gain)
        for index, source in enumerate(sources)
    )
    active = [track for track in tracks if track is not None]
    if not active:
        return np.zeros(obs.n_samples)
    return statistical_sum(active)
