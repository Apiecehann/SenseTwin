"""Granular bed rendering."""
from __future__ import annotations

import math

import numpy as np
from dataclasses import replace

from ...core.constants import AIR_IMPEDANCE
from ...material.si.catalog import resolve_si_material
from ...physics.bodies import BodyGeometrySpec
from ...physics.body import compile_body_resonator
from ...physics.modal.plate import plate_work_fraction
from ...physics.slide.fields import aperture_radiation
from .grains import grain_response
from .modes import band_filter
from .tracks import _resolved_grain_tracks, grain_impacts

_VESSEL_CUES = (
    "basin",
    "bowl",
    "cup",
    "vessel",
    "pot",
    "jar",
    "beaker",
    "mug",
    "pan",
    "tray",
    "dish",
)
_SOLID_PRIMS = {"Cube", "Cylinder", "Sphere", "Capsule", "Cone"}
_POUR_MODES = {"mineral_pour", "shake_pour", "fine_funnel", "cup_shake"}


def _hollow_vessel(obs, wall, support):
    """Shape and whether a tall USD shell is hollow by mass or by name."""
    shape = support.get("shape") or obs.secondary_shape
    prims = set(support.get("primitives") or ())
    name = f"{support.get('asset', '')} {support.get('prim', '')}".lower()
    has_cue = any(token in name for token in _VESSEL_CUES)
    mass = support.get("mass_kg")
    solid_mass = 0.0
    dims = obs.support_dims_m
    if dims and len(dims) == 3:
        solid_mass = wall.density_kg_m3 * math.prod(dims)
    hollow = bool(mass and solid_mass > 0.0 and float(mass) < 0.60 * solid_mass)
    basis = support.get("basis")
    usd_basis = basis in {"usda", "usd", "archived_usda"}
    is_usd = bool(support.get("asset") or usd_basis)
    tall = bool(
        is_usd
        and not (prims & _SOLID_PRIMS)
        and (has_cue or hollow)
        and dims
        and dims[2] > 0.25 * min(dims[:2])
        and obs.vessel_floor_thickness_m > 0.0
    )
    return shape or "", tall


def _receiver_gauge(obs, wall):
    """Span and physical gauge of the receiver floor or shell."""
    dims = obs.support_dims_m
    span = dims[0] if dims else obs.support_length_m
    support = obs.scene_bodies.get("support", {})
    shape, tall = _hollow_vessel(obs, wall, support)
    floor = support.get("floor_dims_m")
    if floor:
        return span, floor[2]
    if shape in {"open_cyl_vessel", "thin_bowl_shell"} or tall:
        return span, obs.vessel_floor_thickness_m
    if dims:
        thin = dims[2] > 0.25 * min(dims[:2])
        if not shape and thin and obs.vessel_floor_thickness_m > 0:
            return span, obs.vessel_floor_thickness_m
        return span, dims[2]
    return span, obs.vessel_floor_thickness_m


def _bed_response(obs, grain, wall, span, gauge, aspect, sr):
    """Contact response on the receiver floor, and on the source vessel."""
    speed = math.sqrt(2 * 9.81 * (grain.grain_radius_m or 0.004))
    tau, cutoff, freq, _ = grain_response(
        grain,
        wall,
        span,
        gauge,
        sr,
        speed,
        aspect,
        obs.grain_mass_kg,
    )
    bed_corner = cutoff
    if obs.source_body_material and obs.granular_submode in _POUR_MODES:
        cup = obs.scene_bodies.get("specimen", {})
        dims = cup.get("dims_m")
        if dims:
            surface = resolve_si_material(obs.source_body_material)
            floor_c = cup.get("floor_dims_m")
            if floor_c:
                thickness = floor_c[2]
            else:
                thickness = obs.vessel_floor_thickness_m
            _, bed_corner, _, _ = grain_response(
                grain,
                surface,
                dims[0],
                thickness,
                sr,
                speed,
                dims[1] / dims[0],
                obs.grain_mass_kg,
            )
    return tau, cutoff, freq, bed_corner, speed


def _grain_source(obs, grain, power, speed, tau, sr):
    """Poisson shot stream blended with sub-grain micro-shear."""
    mass = obs.grain_mass_kg
    if not mass:
        radius = grain.grain_radius_m or 0.004
        mass = 4 * math.pi / 3 * grain.density_kg_m3 * radius ** 3
    true_rate = power / (0.5 * mass * speed ** 2)
    if len(obs.grain_rate_hz_48k) == len(power):
        metered = obs.grain_rate_hz_48k * obs.grain_rate_scale
        true_rate = np.maximum(true_rate, metered)
    occupancy = np.maximum(true_rate / sr, 0.0)
    count_lo_rng, count_hi_rng, shot_rng, micro_rng = (
        np.random.default_rng(s)
        for s in np.random.SeedSequence(obs.seed).spawn(4)
    )
    hi_occ = occupancy > 1.0e6
    z_hi = count_hi_rng.standard_normal(len(occupancy))
    counts_lo = count_lo_rng.poisson(np.where(hi_occ, 0.0, occupancy))
    counts_hi = np.maximum(0.0, occupancy + np.sqrt(occupancy) * z_hi)
    counts = np.where(hi_occ, counts_hi, counts_lo)
    # Smooth, strictly energy-conserving (E[source^2] == 1.0 for EVERY
    # occupancy > 0) blend between whole-grain shots and micro-shear.
    pos_occ = occupancy > 0.0
    safe_occ = np.where(pos_occ, occupancy, 1.0)
    shot = shot_rng.standard_normal(len(power))
    shot = shot * np.sqrt(counts / safe_occ)
    shot = np.where(pos_occ, shot, 0.0)
    micro = micro_rng.standard_normal(len(power))
    # Sparse contacts stay impulsive; only overlapping contacts approach
    # a noise continuum.
    w_shot = 1.0 / (1.0 + true_rate * tau)
    blend = np.sqrt(w_shot) * shot + np.sqrt(1.0 - w_shot) * micro
    return np.where(pos_occ, blend, 0.0)


def _bed_efficiency(obs, wall, grain, gauge, span, aspect, bed_corner):
    """Acoustic efficiency of work delivered to the receiver."""
    admittance = plate_work_fraction(wall, gauge, obs.contact_kd or 0.0)
    grain_loss = 1.0 - math.exp(-math.pi * grain.loss_factor_eta)
    efficiency = admittance * grain_loss
    if obs.granular_submode != "tray_roll" or not obs.support_dims_m:
        return efficiency
    # Rolling particles feed plate modes only from the work left after
    # grain loss, sharing the receiver admittance.
    mass_wall = obs.target_mass_kg
    if not mass_wall:
        mass_wall = wall.density_kg_m3 * span ** 2 * aspect * gauge
    receiver = compile_body_resonator(
        wall,
        BodyGeometrySpec(wall.name, "flat_table", mass_wall,
                         (span, span * aspect, gauge), gauge, "free"))
    radiation = aperture_radiation(receiver, bed_corner)
    return admittance * (grain_loss + (1.0 - grain_loss) * radiation)


def render_grains(obs, sr, mic_gain):
    if "grain_contacts" in obs.scene_bodies:
        props = obs.scene_bodies["grain_contacts"]
        return _resolved_grain_tracks(obs, props, sr, mic_gain)
    grain = resolve_si_material(obs.primary_material)
    grain = replace(
        grain,
        grain_radius_m=obs.grain_radius_m or grain.grain_radius_m,
    )
    wall = resolve_si_material(obs.secondary_material)
    span, gauge = _receiver_gauge(obs, wall)
    aspect = 1 / math.sqrt(2)
    if obs.support_dims_m:
        aspect = obs.support_dims_m[1] / span
    tau, cutoff, freq, bed_corner, speed = _bed_response(
        obs,
        grain,
        wall,
        span,
        gauge,
        aspect,
        sr,
    )
    power = np.zeros(obs.n_samples)
    if len(obs.power_w_48k):
        power = np.maximum(obs.power_w_48k, 0.0)
    source = _grain_source(obs, grain, power, speed, tau, sr)
    efficiency = _bed_efficiency(
        obs,
        wall,
        grain,
        gauge,
        span,
        aspect,
        bed_corner,
    )
    gain = mic_gain * math.sqrt(AIR_IMPEDANCE * efficiency / (4 * math.pi))
    band = (0.35 * bed_corner, 1.15 * bed_corner)
    # Weight each shot by its sample-instant work before filtering so
    # zero-power shots never ring forward into later active bins.
    bed = gain * band_filter(source * np.sqrt(power), band, sr)
    strikes = [ev for ev in obs.events if ev.event_role == "grain"]
    impacts = grain_impacts(
        strikes,
        len(power),
        sr,
        grain,
        wall,
        span,
        gauge,
        aspect,
        mic_gain,
        obs.grain_mass_kg,
        phase_seed=obs.seed + 11,
    )
    meta = {
        "grain_impacts": len(strikes),
        "grain_contact_s": tau,
        "grain_modes_hz": freq.tolist(),
        "grain_cutoff_hz": cutoff,
        "source_bed_cutoff_hz": bed_corner,
        "grain_rate_scale": obs.grain_rate_scale,
    }
    return bed, impacts, meta
