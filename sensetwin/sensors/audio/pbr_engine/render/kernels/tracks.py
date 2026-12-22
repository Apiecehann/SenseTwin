"""Resolved grain tracks and grain impacts."""
from __future__ import annotations

import math

import numpy as np
from dataclasses import replace
from ...core.filters import lfilter

from ...material.si.catalog import resolve_si_material
from .track_bed import _bed_tracks
from .fluid import liquid_entry
from .grain_impact import grain_impacts
from .grains import _bed_compression, _bed_scatter, grain_response
from .soft import _pulse_train
from .statistical import component_key, component_phase
from .modes import signed_pressure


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


def _surface_role_groups(groups, strikes, role_index, role, surface_data):
    for event_index, event in enumerate(strikes.get(role) or ()):
        key = component_key(event, (role, event_index))
        roles = groups.setdefault(key, {})
        roles.setdefault(role_index, [role, surface_data, []])[2].append(event)


def _surface_groups(strikes, surfaces):
    groups = {}
    for role_index, (role, surface_data) in enumerate(surfaces.items()):
        _surface_role_groups(
            groups, strikes, role_index, role, surface_data)
    return groups


def _surface_component(obs, roles, grain, sr, mic_gain):
    total = np.zeros(obs.n_samples)
    for role, surface_data, events in roles.values():
        surface, length, thickness, fraction = surface_data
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
            phase_seed=None,
        )
    return total


def _surface_impacts(obs, strikes, surfaces, grain, sr, mic_gain):
    groups = _surface_groups(strikes, surfaces)
    if not groups:
        return np.zeros(obs.n_samples)
    tracks = (
        component_phase(obs.seed, key)
        * _surface_component(obs, roles, grain, sr, mic_gain)
        for key, roles in groups.items()
    )
    return signed_pressure(tracks)


def _cavity_bands(strikes, grain, liquid, radius):
    """Bin entries in semitones so nearby cavities share one Minnaert mode."""
    capillary = math.sqrt(
        liquid.surface_tension_n_m / (liquid.density_kg_m3 * 9.81)
    )
    cavities = {}
    for event in strikes["water_slap"]:
        froude = event.v_impact_m_s ** 2 / (2 * 9.81 * radius)
        ratio = grain.density_kg_m3 / liquid.density_kg_m3
        cavity = min(radius, capillary) * (froude * ratio) ** 0.125
        band = round(12 * math.log2(cavity / capillary))
        cavities.setdefault(band, []).append(event)
    return capillary, cavities


def _water_groups(cavities):
    groups = {}
    for band, events in cavities.items():
        for index, event in enumerate(events):
            key = component_key(event, ("band", band, index))
            groups.setdefault(key, {}).setdefault(band, []).append(event)
    return groups


def _water_component(obs, bands, grain, liquid, capillary, sr, mic_gain):
    total = np.zeros(obs.n_samples)
    for band, events in bands.items():
        drive = _pulse_train(events, obs.n_samples, sr)
        frequency = capillary * 2 ** (band / 12)
        total += mic_gain * liquid_entry(
            drive,
            frequency,
            liquid.density_kg_m3,
            obs.viscosity_cst,
            sr,
        )
    return total


def _water_slap_impacts(obs, strikes, grain, radius, sr, mic_gain):
    liquid = resolve_si_material(obs.secondary_material)
    capillary, cavities = _cavity_bands(strikes, grain, liquid, radius)
    groups = _water_groups(cavities)
    if not groups:
        return np.zeros(obs.n_samples)
    tracks = (
        component_phase(obs.seed, key) * _water_component(
            obs, bands, grain, liquid, capillary, sr, mic_gain)
        for key, bands in groups.items()
    )
    return signed_pressure(tracks)


def _grain_meta(strikes, surfaces):
    impacts = sum(len(strikes.get(role, ())) for role in surfaces)
    impacts += len(strikes.get("bed_scatter", ()))
    return {
        "grain_impacts": impacts,
        "surface_slaps": len(strikes.get("water_slap", ())),
    }


def _impact_tracks(obs, props, strikes, surfaces, grain, wall, cup,
                   sr, mic_gain):
    builders = (
        (strikes.get("rim_packet"), lambda: _rim_packet_train(
            obs, props, grain, cup, sr, mic_gain, strikes["rim_packet"])),
        (strikes.get("bed_compression"), lambda: _bed_compression(
            obs, props, strikes["bed_compression"], grain, sr, mic_gain,
            phase_seed=obs.seed+39)),
        (obs.granular_submode == "block_drop"
         and strikes.get("bed_scatter"), lambda: _bed_scatter(
             obs, props, strikes["bed_scatter"], grain, wall, sr, mic_gain,
             phase_seed=obs.seed+40)),
        (True, lambda: _surface_impacts(
            obs, strikes, surfaces, grain, sr, mic_gain)),
        (strikes.get("water_slap"), lambda: _water_slap_impacts(
            obs, strikes, grain, grain.grain_radius_m, sr, mic_gain)),
    )
    return [build() for active, build in builders if active]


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
    impact_tracks = _impact_tracks(
        obs, props, strikes, surfaces, grain, wall, cup, sr, mic_gain)
    impacts = signed_pressure(impact_tracks)
    bed = _bed_tracks(obs, props, grain, wall, cup, tool, sr, mic_gain)
    return bed, impacts, _grain_meta(strikes, surfaces)
