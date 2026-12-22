"""Deformation pressure: one-metre hemispace source per soft family."""
from __future__ import annotations

import math

import numpy as np
from ...core.filters import butter, lfilter, sosfilt

from ...core.constants import AIR_IMPEDANCE
from .deform import surface_radiation_efficiency
from .patches import asperity_excitation, patch_excitation
from .soft import sheet_gauge
from .soft_packets import band_pulse, compact_wave, crossings


def deforming_pressure(obs, material, sr):
    """One-metre hemispace source driven by the observed deformation work."""
    sub = obs.soft_submode
    if sub in {"wood_fan_snap", "wood_cleave"}:
        # No resolved radiating area for the continuous texture.
        return np.zeros(obs.n_samples)
    power = np.zeros(obs.n_samples)
    if len(obs.power_w_48k):
        power = np.maximum(obs.power_w_48k, 0., dtype=float)
    props = obs.scene_bodies.get("deforming_surface", {})
    grain = props.get("texture_scale", 1.)
    cell = material.surface_roughness_m * grain
    dims = sorted(obs.specimen_dims_m or (obs.char_length_m,)*3)
    wave, efficiency = _texture(
        obs, material, power, cell, dims, props, grain, sr)
    return wave * math.sqrt(sr * AIR_IMPEDANCE * efficiency / (4 * math.pi))


def _texture(obs, material, power, cell, dims, props, grain, sr):
    sub = obs.soft_submode
    if sub == "open_cell_foam":
        return _foam(obs, material, power, cell, dims, props, sr)
    if sub in {"dough_roll", "crisp_fruit_slice", "slice_board_sweep"}:
        return _wet(obs, material, power, cell, dims, props, sr)
    return _spatial(obs, material, power, cell, dims, props, grain, sr)


def _sample_band(band, sr):
    lo = float(np.clip(band[0], 35., sr*.19))
    hi = float(np.clip(band[1], lo*1.5, sr*.44))
    return lo, hi


def _polarize(obs, amplitude):
    signs = np.random.default_rng(obs.seed).standard_normal(obs.n_samples)
    return np.copysign(amplitude, signs)


def _foam(obs, material, power, cell, dims, props, sr):
    band, efficiency, power = _band_open_cell(
        obs, material, power, cell, dims, props)
    alpha = -math.expm1(-1/(sr*.012))
    envelope = lfilter([alpha], [1., alpha-1.], np.sqrt(power / sr))
    # Unit peak gain makes the causal bandpass contractive on every prefix.
    sos = butter(3, _sample_band(band, sr), btype="bandpass", fs=sr,
                 output="sos")
    return sosfilt(sos, _polarize(obs, envelope)), efficiency


def _wet(obs, material, power, cell, dims, props, sr):
    drive = _polarize(obs, np.sqrt(power / sr))
    band, efficiency = _wet_band(obs, material, cell, dims)
    pulse = band_pulse(_sample_band(band, sr), sr)
    if obs.soft_submode == "crisp_fruit_slice":
        rupture, crack = _rupture(obs, material, power, cell, props, sr)
        wave = compact_wave((.28 * drive, pulse), (.96 * rupture, crack))
    else:
        wave = compact_wave((drive, pulse))
    return np.where(power > 0., wave, 0.), efficiency


def _wet_band(obs, material, cell, dims):
    if obs.soft_submode == "dough_roll":
        return _band_dough(material, cell, dims)
    band = (550., 2200.)
    if obs.soft_submode == "crisp_fruit_slice":
        band = (650., 2600.)
    return band, _cut_efficiency(obs, material, cell)


def renewal_wave(power, slopes, band, sr):
    """Signed outgoing wave in root joules from a sliding surface."""
    drive = crossings(power / sr, slopes)
    return compact_wave((drive, band_pulse(band, sr)))


def _spatial(obs, material, power, cell, dims, props, grain, sr):
    speed = _sliding_speed(obs, power)
    stock = props.get("stock_scale", 1.)
    band, efficiency, slopes, power = _spatial_band(
        obs, material, power, speed, cell, dims, stock, grain, sr)
    wave = renewal_wave(power, slopes, _sample_band(band, sr), sr)
    if obs.soft_submode != "cardboard_score":
        wave = np.where(power > 0., wave, 0.)
    return wave, efficiency


def _spatial_band(obs, material, power, speed, cell, dims, stock, grain, sr):
    sub = obs.soft_submode
    if sub == "cardboard_score":
        return _band_cardboard(
            obs, material, power, speed, dims[1], grain, sr)
    if sub == "velcro_rip":
        return _band_velcro(
            obs, material, power, speed, cell, dims[1], stock, sr)
    return _band_fabric(obs, material, power, speed, cell, dims, stock, sr)


def _sliding_speed(obs, power):
    if len(obs.slip_speed_48k) == obs.n_samples:
        return abs(obs.slip_speed_48k)
    return power / max(obs.mass_kg * 9.81 * obs.contact_mu, .001)


def _band_open_cell(obs, material, power, cell, dims, props):
    """Unsteady Darcy flow through an open-cell foam."""
    throat = cell*(1.-material.porosity_fibrous)
    viscous = 1.51e-5/(math.pi*throat**2)
    frame = material.wave_speed_m_s/(4*dims[0])
    corner = math.hypot(viscous, frame)
    band = (corner*1.10, corner*2.65)
    efficiency = surface_radiation_efficiency(
        material, dims[1]*dims[0], dims[0], corner)
    diameter = props.get("sphere_diameter_m")
    if diameter and props.get("pad_area_m2"):
        patch = min(props["pad_area_m2"], math.pi*(diameter/2)**2)
        efficiency *= 2*patch/(math.pi*diameter**2)
        frame = material.wave_speed_m_s/(4*math.sqrt(patch/math.pi))
        corner = math.hypot(viscous, frame)
        band = (corner*.88, corner*2.20)
    if len(obs.flow_mod_48k) == obs.n_samples:
        strain_rate = obs.flow_mod_48k
        power = power*strain_rate**2/(1.+strain_rate**2)
    return band, efficiency, power


def _require_fabric(sub):
    if sub not in {"fabric_rub", "fabric_fold", "fabric_drape",
                   "yarn_creak", "rope_snap"}:
        raise ValueError(f"Unknown distributed deformation {sub}")


def _band_fabric(obs, material, power, speed, cell, dims, stock, sr):
    """Fine filament crossings in fabric, yarn or rope."""
    sub = obs.soft_submode
    _require_fabric(sub)
    width = dims[1]
    fibre = cell / math.sqrt(max(1., width/cell)*(1.+obs.contact_mu))
    shear = material.wave_speed_m_s/math.sqrt(2*(1+material.poisson))
    length = math.sqrt(width*cell*stock)
    corner = shear/(2*math.pi*length)
    if sub in {"yarn_creak", "rope_snap"}:
        corner *= math.sqrt(material.surface_roughness_m/width)
        speed = _yarn_speed(obs, dims, speed)
        power = power*speed/(speed+cell*10)
    source = patch_excitation(speed, fibre, width, sr, obs.seed)
    band = (corner/12, corner*.75)
    porosity = 1.-material.porosity_fibrous
    efficiency = surface_radiation_efficiency(
        material, width*dims[0], min(dims), corner) * porosity / 3
    if sub == "yarn_creak":
        efficiency *= material.porosity_fibrous**2
    return band, efficiency, source, power


def _yarn_speed(obs, dims, speed):
    """RMS rim speed over a circular fibre cross-section."""
    if len(obs.angular_speed_48k) != obs.n_samples:
        return speed
    rim = obs.angular_speed_48k * min(dims) / 2
    torsion = np.minimum(1., rim / (speed + 1.e-12))
    return speed / np.sqrt(1. + torsion**2)


def _band_dough(material, cell, dims):
    """Wet viscoelastic sheet with a thin moving skin."""
    corner = material.wave_speed_m_s/(2*math.pi*math.sqrt(cell*dims[0]))
    band = (corner/6, corner*1.4)
    efficiency = surface_radiation_efficiency(
        material, math.prod(dims[:2]), min(dims), corner) / 3
    return band, efficiency


def _band_cardboard(obs, material, power, speed, width, grain, sr):
    """Irreversible cellulose microfolds across an advancing crease."""
    gauge = sheet_gauge(obs, material)
    pitch = math.sqrt(gauge*width)*grain**.25
    source = patch_excitation(speed, pitch, width, sr, obs.seed)
    flex = gauge*material.wave_speed_m_s/math.sqrt(12*(1-material.poisson**2))
    corner = math.pi*flex/(2*(2*pitch)**2)
    band = (corner*.20, corner*1.35)
    efficiency = surface_radiation_efficiency(
        material, width*pitch, gauge, corner) / 4
    return band, efficiency, source, power


def _cut_efficiency(obs, material, cell):
    span = min(obs.specimen_dims_m or (cell,))
    area = max(cell*span, cell*cell)
    return surface_radiation_efficiency(material, area, span, 3000.0)


def _rupture(obs, material, power, cell, props, sr):
    """The blade flank couples neighbouring cells into fracture clusters."""
    sections = props.get("cut_sections_m") or [(0., .04)]
    cluster = math.sqrt(cell*(sections[0][1]-sections[0][0])/2)
    rate = power/(material.fracture_energy_j_m2*cluster**2)
    arrivals = asperity_excitation(rate, 1., sr, obs.seed+1)
    band = _sample_band((1500., 5500.), sr)
    return crossings(power / sr, arrivals), band_pulse(band, sr)


def _band_velcro(obs, material, power, speed, cell, width, stock, sr):
    """Cantilever-like hooks releasing in groups along the peel front."""
    pitch = cell*stock
    source = patch_excitation(speed, pitch, width, sr, obs.seed)
    band = (1100./stock, 5700./stock)
    gauge = min(obs.specimen_dims_m or (pitch,))
    efficiency = surface_radiation_efficiency(
        material, width*pitch, gauge, 2500/stock)
    return band, efficiency / 2, source, power
