"""Resolved grain tracks and grain impacts."""
from __future__ import annotations

import math
import numpy as np
from ...core.constants import AIR_IMPEDANCE
from ...physics.modal.plate import plate_work_fraction
from ...material.si.catalog import resolve_si_material
from dataclasses import replace
from scipy.signal import lfilter

from .fluid import liquid_entry
from .grains import _bed_compression, _bed_scatter, grain_response
from .modes import band_filter, modal_kernel
from .soft import _pulse_train


def _resolved_grain_tracks(obs, props, sr, mic_gain):
    """Radiate each independent contact at the material it actually strikes."""
    grain = replace(resolve_si_material(obs.primary_material), grain_radius_m=obs.grain_radius_m)
    radius = grain.grain_radius_m
    wall = resolve_si_material(obs.receiver_body_material)
    cup = resolve_si_material(obs.source_body_material)
    tool = resolve_si_material(props["tool_material"])
    span = props["receiver_span_m"]
    gauge = obs.vessel_floor_thickness_m
    bed_depth = props["bed_depth_m"]
    # A contacting pair loads its neighbours on a span of a few diameters.
    # One exposed hemisphere radiates; the other hemisphere is screened.
    surfaces = {
        "grain": (wall, span, gauge, 1.),
        # The bowl itself radiates to air. Added water mass loads the wet mode.
        "submerged_floor": (wall, span, gauge, wall.density_kg_m3*gauge /
                            (wall.density_kg_m3*gauge + 998.*span/2)),
        "dry_chute_grain": (cup, props["cup_span_m"], props["cup_gauge_m"], 1.),
        "tool_grain": (tool, props["tool_span_m"], props["tool_gauge_m"], 1.),
        "grain_pair": (grain, 6*radius, radius, .5),
    }
    impacts = np.zeros(obs.n_samples)
    strikes = {}
    for ev in obs.events:
        role = ev.event_role
        if obs.granular_submode == "block_drop" and role == "grain_pair":
            role = "bed_scatter"  # Previously captured surface collisions.
        strikes.setdefault(role, []).append(ev)
    if strikes.get("rim_packet"):
        # The lip friction speed is set by grain diameter and friction.
        # All grains have the same unit response; convolve their resolved
        # impulse train once instead of evaluating thousands of identical modes.
        packets = strikes["rim_packet"]
        lip_span, lip_gauge = props["cup_span_m"], props["cup_gauge_m"]
        ref = replace(packets[0], time_s=0., energy_j=1./sr, tau_c_s=None)
        _, _, _, rt = grain_response(grain, cup, lip_span, lip_gauge, sr, ref.v_impact_m_s, 1., obs.grain_mass_kg)
        kernel = grain_impacts([ref], max(2, math.ceil(max(rt)*sr)), sr, grain, cup, lip_span,
                               lip_gauge, 1., mic_gain, obs.grain_mass_kg, panel_mass=cup.density_kg_m3*lip_span**2*lip_gauge)
        drive = np.zeros(obs.n_samples)
        rng = np.random.default_rng(obs.seed+3)
        for e in packets:
            count = max(1, round(2*e.energy_j/(obs.grain_mass_kg*e.v_impact_m_s**2)))
            at = np.ceil((e.time_s + rng.random(count)*props["frame_duration_s"])*sr).astype(int)
            np.add.at(drive, at[at < obs.n_samples], math.sqrt(sr*e.energy_j/count))
        impacts += lfilter(kernel, [1.], drive)
    if strikes.get("bed_compression"):
        impacts += _bed_compression(obs, props, strikes["bed_compression"], grain, sr, mic_gain)
    if obs.granular_submode == "block_drop" and strikes.get("bed_scatter"):
        impacts += _bed_scatter(obs, props, strikes["bed_scatter"], grain, wall, sr, mic_gain)
    for role, (surface, length, thickness, fraction) in surfaces.items():
        events = strikes.get(role)
        if events:
            impacts += math.sqrt(fraction)*grain_impacts(
                events, obs.n_samples, sr, grain, surface,
                length, thickness, 1., mic_gain, obs.grain_mass_kg,
                panel_mass=surface.density_kg_m3*length**2*thickness if role != "grain_pair" else None)
    if strikes.get("water_slap"):
        # Balance the bead's momentum flux with the inertia of displaced water.
        # Bin in semitones to reuse the finite Minnaert response for nearby entries.
        liquid = resolve_si_material(obs.secondary_material)
        capillary = math.sqrt(liquid.surface_tension_n_m/(liquid.density_kg_m3*9.81))
        cavities = {}
        for e in strikes["water_slap"]:
            froude = e.v_impact_m_s**2/(2*9.81*radius)
            density_ratio = grain.density_kg_m3/liquid.density_kg_m3
            cavity = min(radius, capillary)*(froude*density_ratio)**.125
            band = round(12*math.log2(cavity/capillary))
            cavities.setdefault(band, []).append(e)
        for band, events in cavities.items():
            drive = _pulse_train(events, obs.n_samples, sr)
            impacts += mic_gain*liquid_entry(drive, capillary*2**(band/12), liquid.density_kg_m3,
                                             obs.viscosity_cst, sr)

    bed = np.zeros(obs.n_samples)
    speed = math.sqrt(2*9.81*radius)
    upstream = resolve_si_material(props["funnel_material"]) if obs.granular_submode == "fine_funnel" else cup
    digging = obs.granular_submode in {"scoop", "rake"}
    for index, (power, surface) in enumerate(((obs.power_w_48k, tool if digging else wall),
                                              (obs.aux_power_w_48k, upstream))):
        if not np.any(power):
            continue
        length, thickness = span, gauge
        if digging:
            length, thickness = props["tool_span_m"], props["tool_gauge_m"]
        elif index == 1:
            part = "funnel" if obs.granular_submode == "fine_funnel" else "cup"
            length, thickness = props[part+"_span_m"], props[part+"_gauge_m"]
        _, corner, _, _ = grain_response(grain, surface, length, thickness, sr, speed, 1., obs.grain_mass_kg)
        # The wall bends coherently over a finite contact patch. A packed
        # bed spreads that patch and attenuates transfer to the buried floor.
        cushion = 1. + (bed_depth/max(gauge, 2*radius) if index == 0 and not digging else 0.)
        flex = thickness*surface.wave_speed_m_s/math.sqrt(12*(1-surface.poisson**2))
        fundamental = math.pi*flex/length**2
        center = min(.28*sr, math.sqrt(corner*fundamental)/cushion**.25)
        loss = 1. - math.exp(-math.pi*(surface.loss_factor_eta + grain.loss_factor_eta))
        efficiency = plate_work_fraction(surface, thickness, obs.contact_kd or 0.)*loss/cushion
        rng = np.random.default_rng(obs.seed+index)
        if ((index == 1 and obs.granular_submode == "fine_funnel") or
                (index == 0 and obs.granular_submode == "mineral_pour" and radius < .003)):
            # Stratify real arrivals within each integrated count, carrying
            # the fractional count across frames. Squared pulse area is work.
            rate = obs.grain_rate_hz_48k
            phase = np.cumsum(rate)/sr
            if index == 0:
                # Loose grains cover the initially compact bed. The acoustic
                # path back through the deposit grows with landed volume.
                area = math.pi*span*min(span, props["cup_span_m"])/4
                cover = phase*obs.grain_mass_kg/(.64*grain.density_kg_m3*area)
                penetration = math.sqrt(radius*max(bed_depth, props["cup_span_m"]/2))
                power = power*np.exp(-cover/penetration)
            marks = np.arange(math.ceil(phase[-1]))
            at = np.searchsorted(phase, marks + rng.random(len(marks)), side="right")
            at = at[at < len(rate)]
            signs = np.random.default_rng(obs.seed+2).standard_normal(len(at))
            texture = np.bincount(at, weights=signs*np.sqrt(sr/rate[at]), minlength=len(rate))
        else:
            texture = rng.standard_normal(obs.n_samples)
        bed += mic_gain*math.sqrt(AIR_IMPEDANCE*efficiency/(4*math.pi))*band_filter(
            np.sqrt(power)*texture, (.28*center, 1.4*center), sr)
    return bed, impacts, {"grain_impacts": sum(len(strikes.get(role, ())) for role in surfaces) + len(strikes.get("bed_scatter", ())),
                          "surface_slaps": len(strikes.get("water_slap", ()))}

def grain_impacts(events, samples, sr, grain, wall, span, gauge, aspect, mic_gain, mass=None, *, panel_mass=None):
    """Render each arriving packet with its observed normal velocity, duration, and work."""
    impedance = math.sqrt(wall.youngs_pa*wall.density_kg_m3)
    transmission = 4*impedance*AIR_IMPEDANCE/(impedance+AIR_IMPEDANCE)**2
    gain = mic_gain*math.sqrt(AIR_IMPEDANCE*transmission/(4*math.pi))
    result = np.zeros(samples)
    kernels = {}
    clip_end = samples / float(sr)
    # Accumulate coincident packets sharing the same (sample, speed, tau) in JOULES before sqrt.
    grouped: dict[tuple[int, float, float | None], float] = {}
    grain_mass = mass or 4*math.pi*grain.density_kg_m3*(grain.grain_radius_m or .004)**3/3
    for ev in events:
        if not (0.0 <= ev.time_s < clip_end) or ev.energy_j <= 0.0:
            continue
        i = min(samples - 1, int(round(ev.time_s * sr)))
        if ev.v_impact_m_s is not None and math.isfinite(ev.v_impact_m_s) and abs(ev.v_impact_m_s) > 0.0:
            speed = abs(float(ev.v_impact_m_s))
        else:
            speed = math.sqrt(2.0 * float(ev.energy_j) / grain_mass)
        tau_ov = float(ev.tau_c_s) if (ev.tau_c_s is not None and math.isfinite(ev.tau_c_s) and ev.tau_c_s > 0.0) else None
        key = (i, speed, tau_ov)
        grouped[key] = grouped.get(key, 0.0) + float(ev.energy_j)

    for (i, speed, tau_ov), energy_j in grouped.items():
        k_key = (speed, tau_ov)
        if k_key not in kernels:
            _, corner, freq, rt = grain_response(grain, wall, span, gauge, sr, speed, aspect, mass, tau_override=tau_ov)
            # A finite contact footprint averages out shorter bending waves.
            weights = 1/np.sqrt(1+(freq/corner)**4)
            if panel_mass:
                # Asperity heights spread the loading front over sigma/v.
                # Compliant rough grains excite less high-frequency bending.
                rise_time = math.hypot(grain.surface_roughness_m, wall.surface_roughness_m)/speed
                weights /= np.sqrt(1.+(2*math.pi*freq*rise_time)**2)
            kernel = modal_kernel(freq, rt, weights, sr)
            if panel_mass:
                # A finite panel accepts momentum into its flexural modes.
                # Mean squared simply supported mode shape is one quarter.
                modal_mass = panel_mass/4
                transfer = 4*grain_mass*modal_mass/(grain_mass+modal_mass)**2
                # Air loading acts only during the mechanical decay time.
                decay_time = np.average(rt, weights=weights**2)/math.log(1000.)
                air_loss = -math.expm1(-AIR_IMPEDANCE*decay_time/(wall.density_kg_m3*gauge))
                kernel *= math.sqrt(1. + (1.-transmission)*transfer*air_loss/transmission)
            kernels[k_key] = kernel
        kernel = kernels[k_key][:samples-i]
        result[i:i+len(kernel)] += gain*math.sqrt(sr*energy_j)*kernel
    return result
