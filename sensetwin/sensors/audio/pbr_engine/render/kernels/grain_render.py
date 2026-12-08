"""Granular bed rendering."""
from __future__ import annotations

import math
import numpy as np
from ...core.constants import AIR_IMPEDANCE
from ...physics.slide.fields import panel_radiation
from ...physics.modal.plate import plate_work_fraction
from ...material.si.catalog import resolve_si_material
from dataclasses import replace

from .grains import grain_response
from .modes import band_filter
from .tracks import _resolved_grain_tracks, grain_impacts


def render_grains(obs, sr, mic_gain):
    if "grain_contacts" in obs.scene_bodies:
        return _resolved_grain_tracks(obs, obs.scene_bodies["grain_contacts"], sr, mic_gain)
    grain = resolve_si_material(obs.primary_material)
    grain = replace(grain, grain_radius_m=obs.grain_radius_m or grain.grain_radius_m)
    wall = resolve_si_material(obs.secondary_material)
    span = obs.support_dims_m[0] if obs.support_dims_m else obs.support_length_m
    support = obs.scene_bodies.get("support", {})
    floor = support.get("floor_dims_m")
    # Derive physical gauge from actual floor/shell geometry:
    # - explicit floor submesh or shell shape uses floor thickness;
    # - tall USD vessel meshes (without a solid Cube/Cylinder/Sphere primitive) use vessel_floor_thickness_m;
    # - explicit solid blocks/plates (config/physical_spec/Cube) retain their full solid thickness.
    supp_shape = support.get("shape") or obs.secondary_shape
    supp_prims = set(support.get("primitives") or ())
    supp_name_lc = f"{support.get('asset', '')} {support.get('prim', '')}".lower()
    has_vessel_cue = any(
        tok in supp_name_lc
        for tok in ("basin", "bowl", "cup", "vessel", "pot", "jar", "beaker", "mug", "pan", "tray", "dish")
    )
    supp_mass = support.get("mass_kg")
    solid_box_mass = (
        wall.density_kg_m3 * math.prod(obs.support_dims_m)
        if (obs.support_dims_m and len(obs.support_dims_m) == 3) else 0.0
    )
    is_hollow_by_mass = bool(supp_mass and solid_box_mass > 0.0 and float(supp_mass) < 0.60 * solid_box_mass)
    is_tall_usd_vessel = bool(
        (support.get("asset") or support.get("basis") in {"usda", "usd", "archived_usda"})
        and not (supp_prims & {"Cube", "Cylinder", "Sphere", "Capsule", "Cone"})
        and (has_vessel_cue or is_hollow_by_mass)
        and obs.support_dims_m
        and obs.support_dims_m[2] > 0.25 * min(obs.support_dims_m[:2])
        and obs.vessel_floor_thickness_m > 0.0
    )
    if floor:
        gauge = floor[2]
    elif supp_shape in {"open_cyl_vessel", "thin_bowl_shell"} or is_tall_usd_vessel:
        gauge = obs.vessel_floor_thickness_m
    elif (not supp_shape) and obs.support_dims_m and obs.support_dims_m[2] > 0.25 * min(obs.support_dims_m[:2]) and obs.vessel_floor_thickness_m > 0:
        gauge = obs.vessel_floor_thickness_m
    elif obs.support_dims_m:
        gauge = obs.support_dims_m[2]
    else:
        gauge = obs.vessel_floor_thickness_m
    aspect = obs.support_dims_m[1]/span if obs.support_dims_m else 1/math.sqrt(2)
    speed = math.sqrt(2*9.81*(grain.grain_radius_m or .004))
    tau, cutoff, freq, _ = grain_response(grain, wall, span, gauge, sr, speed, aspect, obs.grain_mass_kg)
    bed_corner = cutoff
    if obs.source_body_material and obs.granular_submode in {"mineral_pour","shake_pour","fine_funnel","cup_shake"}:
        # Distributed work follows grains moving along the source vessel.
        # Timed arrivals below excite the receiving surface.
        cup = obs.scene_bodies.get("specimen",{})
        dims = cup.get("dims_m")
        if dims:
            surface = resolve_si_material(obs.source_body_material)
            floor_c = cup.get("floor_dims_m")
            thickness = floor_c[2] if floor_c else obs.vessel_floor_thickness_m
            _,bed_corner,_,_ = grain_response(grain,surface,dims[0],thickness,sr,speed,dims[1]/dims[0],obs.grain_mass_kg)
    power = np.maximum(obs.power_w_48k, 0.) if len(obs.power_w_48k) else np.zeros(obs.n_samples)
    count_lo_rng, count_hi_rng, shot_rng, micro_rng = [
        np.random.default_rng(s) for s in np.random.SeedSequence(obs.seed).spawn(4)
    ]
    # Physical arrivals determine fine structure. Allow lambda > 1 Poisson occupancy
    # using independent index-aligned causal streams so suffix occupancy never shifts prefix draws!
    mass = obs.grain_mass_kg or 4*math.pi/3*grain.density_kg_m3*(grain.grain_radius_m or .004)**3
    true_rate = power/(.5*mass*speed**2)
    if len(obs.grain_rate_hz_48k) == len(power):
        true_rate = np.maximum(true_rate, obs.grain_rate_hz_48k*obs.grain_rate_scale)
    occupancy = np.maximum(true_rate / sr, 0.0)
    hi_occ = occupancy > 1.0e6
    z_hi = count_hi_rng.standard_normal(len(occupancy))
    counts_lo = count_lo_rng.poisson(np.where(hi_occ, 0.0, occupancy))
    counts_hi = np.maximum(0.0, occupancy + np.sqrt(occupancy) * z_hi)
    counts = np.where(hi_occ, counts_hi, counts_lo)
    # Smooth, strictly energy-conserving (E[source^2] == 1.0 for EVERY occupancy > 0) blend
    # between discrete whole-grain Poisson shots (dense flows) and continuous sub-grain micro-shear.
    pos_occ = occupancy > 0.0
    safe_occ = np.where(pos_occ, occupancy, 1.0)
    shot = np.where(pos_occ, shot_rng.standard_normal(len(power)) * np.sqrt(counts / safe_occ), 0.0)
    micro = micro_rng.standard_normal(len(power))
    # Sparse, macroscopically resolvable contacts stay impulsive even at
    # low occupancy. Only overlapping contacts approach a noise continuum.
    w_shot = 1. / (1. + true_rate * tau)
    source = np.where(pos_occ, np.sqrt(w_shot) * shot + np.sqrt(1.0 - w_shot) * micro, 0.0)
    # Weight each shot by its own sample-instant work BEFORE filtering so zero-power shots
    # never ring forward into later active bins!
    admittance = plate_work_fraction(wall, gauge, obs.contact_kd or 0.)
    grain_loss = 1.0 - math.exp(-math.pi * grain.loss_factor_eta)
    efficiency = admittance * grain_loss
    if obs.granular_submode == "tray_roll" and obs.support_dims_m:
        # Rolling particles feed plate modes ONLY from the work remaining after grain loss,
        # sharing the common receiver admittance so total acoustic efficiency stays strictly <= 1.0.
        mass_wall = obs.target_mass_kg or wall.density_kg_m3 * span**2 * aspect * gauge
        radiation = panel_radiation(wall, (span, span * aspect, gauge), mass_wall, bed_corner)
        efficiency = admittance * (grain_loss + (1.0 - grain_loss) * radiation)
    bed = mic_gain * math.sqrt(AIR_IMPEDANCE * efficiency / (4 * math.pi)) * band_filter(
        source * np.sqrt(power), (.35 * bed_corner, 1.15 * bed_corner), sr)
    strikes = [ev for ev in obs.events if ev.event_role == "grain"]
    impacts = grain_impacts(strikes, len(power), sr, grain, wall, span, gauge, aspect, mic_gain, obs.grain_mass_kg)
    return bed, impacts, {"grain_impacts": len(strikes), "grain_contact_s": tau,
                          "grain_modes_hz": freq.tolist(), "grain_cutoff_hz": cutoff,
                            "source_bed_cutoff_hz": bed_corner,"grain_rate_scale": obs.grain_rate_scale}
