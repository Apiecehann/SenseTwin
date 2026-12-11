"""Resolved grain tracks and grain impacts."""
from __future__ import annotations

import math

import numpy as np
from dataclasses import replace
from scipy.signal import lfilter

from ...material.si.catalog import resolve_si_material
from .track_bed import _bed_tracks
from .fluid import liquid_entry
from .grain_impact import grain_impacts
from .phases import event_phases
from .grains import _bed_compression, _bed_scatter, grain_response
from .soft import _pulse_train


def _grain_surfaces(obs, props, grain, wall, cup, tool):
    """Contact surfaces and the share of each that radiates to air."""
    radius = grain.grain_radius_m
    span = props["receiver_span_m"]
    gauge = obs.vessel_floor_thickness_m
    wall_mass = wall.density_kg_m3 * gauge
    wet_share = wall_mass / (wall_mass + 998.0 * span / 2)
    return {
        "grain": (wall, span, gauge, 1.0),
        "submerged_floor": (wall, span, gauge, wet_share),
        "dry_chute_grain": (
            cup,
            props["cup_span_m"],
            props["cup_gauge_m"],
            1.0,
        ),
        "tool_grain": (tool, props["tool_span_m"], props["tool_gauge_m"], 1.0),
        "grain_pair": (grain, 6 * radius, radius, 0.5),
    }


def _strike_roles(obs):
    strikes = {}
    for ev in obs.events:
        role = ev.event_role
        if obs.granular_submode == "block_drop" and role == "grain_pair":
            role = "bed_scatter"  # Previously captured surface collisions.
        strikes.setdefault(role, []).append(ev)
    return strikes


def _rim_packet_train(obs, props, grain, cup, sr, mic_gain, packets):
    """Convolve one unit grain kernel with the resolved lip impulse train."""
    lip_span = props["cup_span_m"]
    lip_gauge = props["cup_gauge_m"]
    ref = replace(packets[0], time_s=0.0, energy_j=1.0 / sr, tau_c_s=None)
    _, _, _, rt = grain_response(
        grain,
        cup,
        lip_span,
        lip_gauge,
        sr,
        ref.v_impact_m_s,
        1.0,
        obs.grain_mass_kg,
    )
    kernel = grain_impacts(
        [ref],
        max(2, math.ceil(max(rt) * sr)),
        sr,
        grain,
        cup,
        lip_span,
        lip_gauge,
        1.0,
        mic_gain,
        obs.grain_mass_kg,
        panel_mass=cup.density_kg_m3 * lip_span ** 2 * lip_gauge,
    )
    drive = np.zeros(obs.n_samples)
    rng = np.random.default_rng(obs.seed + 3)
    for e in packets:
        speed_sq = e.v_impact_m_s ** 2
        count = max(1, round(2 * e.energy_j / (obs.grain_mass_kg * speed_sq)))
        offsets = rng.random(count) * props["frame_duration_s"]
        at = np.ceil((e.time_s + offsets) * sr).astype(int)
        value = math.sqrt(sr * e.energy_j / count)
        np.add.at(drive, at[at < obs.n_samples], value)
    return lfilter(kernel, [1.0], drive)


def _surface_impacts(obs, strikes, surfaces, grain, sr, mic_gain):
    total = np.zeros(obs.n_samples)
    for role_index, (role, surface_data) in enumerate(surfaces.items()):
        surface, length, thickness, fraction = surface_data
        events = strikes.get(role)
        if not events:
            continue
        panel_mass = None
        if role != "grain_pair":
            panel_mass = surface.density_kg_m3 * length ** 2 * thickness
        total += math.sqrt(fraction) * grain_impacts(
            events,
            obs.n_samples,
            sr,
            grain,
            surface,
            length,
            thickness,
            1.0,
            mic_gain,
            obs.grain_mass_kg,
            panel_mass=panel_mass,
            phase_seed=obs.seed + 20 + role_index,
        )
    return total


def _water_slap_impacts(obs, strikes, grain, radius, sr, mic_gain):
    """Bin entries in semitones so nearby cavities share one Minnaert mode."""
    liquid = resolve_si_material(obs.secondary_material)
    capillary = math.sqrt(
        liquid.surface_tension_n_m / (liquid.density_kg_m3 * 9.81)
    )
    cavities = {}
    for e in strikes["water_slap"]:
        froude = e.v_impact_m_s ** 2 / (2 * 9.81 * radius)
        ratio = grain.density_kg_m3 / liquid.density_kg_m3
        cavity = min(radius, capillary) * (froude * ratio) ** 0.125
        band = round(12 * math.log2(cavity / capillary))
        cavities.setdefault(band, []).append(e)
    total = np.zeros(obs.n_samples)
    phases = event_phases(obs.seed + 30, len(cavities))
    for phase, (band, events) in zip(phases, cavities.items()):
        drive = _pulse_train(events, obs.n_samples, sr)
        frequency = capillary * 2 ** (band / 12)
        total += phase * mic_gain * liquid_entry(
            drive,
            frequency,
            liquid.density_kg_m3,
            obs.viscosity_cst,
            sr,
        )
    return total


def _grain_meta(strikes, surfaces):
    impacts = sum(len(strikes.get(role, ())) for role in surfaces)
    impacts += len(strikes.get("bed_scatter", ()))
    return {
        "grain_impacts": impacts,
        "surface_slaps": len(strikes.get("water_slap", ())),
    }


def _resolved_grain_tracks(obs, props, sr, mic_gain):
    """Radiate each independent contact at the material it actually strikes."""
    grain = replace(
        resolve_si_material(obs.primary_material),
        grain_radius_m=obs.grain_radius_m,
    )
    wall = resolve_si_material(obs.receiver_body_material)
    cup = resolve_si_material(obs.source_body_material)
    tool = resolve_si_material(props["tool_material"])
    surfaces = _grain_surfaces(obs, props, grain, wall, cup, tool)
    strikes = _strike_roles(obs)
    impacts = np.zeros(obs.n_samples)
    if strikes.get("rim_packet"):
        impacts += _rim_packet_train(
            obs,
            props,
            grain,
            cup,
            sr,
            mic_gain,
            strikes["rim_packet"],
        )
    if strikes.get("bed_compression"):
        impacts += _bed_compression(
            obs,
            props,
            strikes["bed_compression"],
            grain,
            sr,
            mic_gain,
            phase_seed=obs.seed + 39,
        )
    if obs.granular_submode == "block_drop" and strikes.get("bed_scatter"):
        impacts += _bed_scatter(
            obs,
            props,
            strikes["bed_scatter"],
            grain,
            wall,
            sr,
            mic_gain,
            phase_seed=obs.seed + 40,
        )
    impacts += _surface_impacts(obs, strikes, surfaces, grain, sr, mic_gain)
    if strikes.get("water_slap"):
        impacts += _water_slap_impacts(
            obs,
            strikes,
            grain,
            grain.grain_radius_m,
            sr,
            mic_gain,
        )
    bed = _bed_tracks(obs, props, grain, wall, cup, tool, sr, mic_gain)
    return bed, impacts, _grain_meta(strikes, surfaces)
