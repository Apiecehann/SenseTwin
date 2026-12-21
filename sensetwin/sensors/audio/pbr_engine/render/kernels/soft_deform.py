"""Deformation pressure: one-metre hemispace source per soft family."""
from __future__ import annotations

import math
import numpy as np

from ...core.constants import AIR_IMPEDANCE
from scipy.signal import lfilter

from .modes import band_filter
from .patches import asperity_excitation, patch_excitation
from .soft import sheet_gauge
from .soft_packets import band_pulse, compact_wave, crossings
from .deform import surface_radiation_efficiency


def deforming_pressure(obs, material, sr):
    """One-metre hemispace source driven by the observed deformation work."""
    n = obs.n_samples
    power = np.zeros(n)
    if len(obs.power_w_48k):
        power = np.maximum(obs.power_w_48k, 0.)
    props = obs.scene_bodies.get("deforming_surface", {})
    stock = props.get("stock_scale", 1.)
    grain = props.get("texture_scale", 1.)
    cell = material.surface_roughness_m*grain
    dims = sorted(obs.specimen_dims_m or (obs.char_length_m,)*3)
    width = dims[1]
    speed = _sliding_speed(obs, power)
    sub = obs.soft_submode
    source = np.random.default_rng(obs.seed).standard_normal(n)
    band, efficiency, source, wet_shear, power = _family_band(
        obs, material, sub, source, power, speed, cell, width, dims,
        props, stock, grain, sr)
    if efficiency is None:
        # No resolved radiating area/impedance: disable rather than invent eta.
        return np.zeros(n)
    lo = float(np.clip(band[0], 35., sr*.19))
    hi = float(np.clip(band[1], lo*1.5, sr*.44))
    texture = _texture(sub, power, source, wet_shear, (lo, hi), sr)
    return texture*math.sqrt(AIR_IMPEDANCE*efficiency/(4*math.pi))


def _sliding_speed(obs, power):
    if len(obs.slip_speed_48k) == obs.n_samples:
        return abs(obs.slip_speed_48k)
    return power / max(obs.mass_kg * 9.81 * obs.contact_mu, .001)


def _texture(sub, power, source, wet_shear, band, sr):
    if sub == "cardboard_score":
        drive = crossings(power, source)
        return compact_wave((drive, band_pulse(band, sr)))
    return _continuous_texture(sub, power, source, wet_shear, band, sr)


def _continuous_texture(sub, power, source, wet_shear, band, sr):
    envelope = _deform_envelope(sub, power, sr)
    texture = band_filter(source*envelope, band, sr)
    if wet_shear is not None:
        texture += wet_shear
    if sub != "open_cell_foam":
        texture = np.where(power > 0., texture, 0.)
    return texture


def _family_band(obs, material, sub, source, power, speed, cell, width, dims,
                 props, stock, grain, sr):
    """Dispatch the soft family and return its band and source terms."""
    if sub == "open_cell_foam":
        return _band_open_cell(
            obs, material, source, power, cell, width, dims, props)
    fabric_subs = {"fabric_rub", "fabric_fold", "fabric_drape",
                   "yarn_creak", "rope_snap"}
    if sub in fabric_subs:
        return _band_fabric(
            obs, material, sub, source, power, speed, cell, width, dims,
            stock, sr)
    if sub == "dough_roll":
        return _band_dough(material, source, power, cell, dims)
    if sub == "wood_fan_snap":
        return _band_wood_fan(source, power, stock)
    if sub == "cardboard_score":
        return _band_cardboard(
            obs, material, source, power, speed, width, grain, sr)
    if sub in {"crisp_fruit_slice", "slice_board_sweep"}:
        return _band_crisp(obs, material, sub, source, power, cell, props, sr)
    if sub == "velcro_rip":
        return _band_velcro(
            obs, material, source, power, speed, cell, width, stock, sr)
    if sub == "wood_cleave":
        return _band_wood_cleave(source, power, grain)
    raise ValueError(f"Unknown distributed deformation {sub}")


def _band_open_cell(obs, material, source, power, cell, width, dims, props):
    """Unsteady Darcy flow through an open-cell foam."""
    throat = cell*(1.-material.porosity_fibrous)
    viscous = 1.51e-5/(math.pi*throat**2)
    frame = material.wave_speed_m_s/(4*dims[0])
    corner = math.hypot(viscous, frame)
    band = (corner*1.10, corner*2.65)
    efficiency = surface_radiation_efficiency(
        material, width*dims[0], dims[0], corner)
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
    return band, efficiency, source, None, power


def _band_fabric(obs, material, sub, source, power, speed, cell, width, dims,
                 stock, sr):
    """Fine filament crossings in fabric, yarn or rope."""
    fibre = cell / math.sqrt(max(1., width/cell)*(1.+obs.contact_mu))
    source = patch_excitation(speed, fibre, width, sr, obs.seed)
    shear = material.wave_speed_m_s/math.sqrt(2*(1+material.poisson))
    length = math.sqrt(width*cell*stock)
    corner = shear/(2*math.pi*length)
    if sub in {"yarn_creak", "rope_snap"}:
        corner *= math.sqrt(material.surface_roughness_m/width)
        if len(obs.angular_speed_48k) == obs.n_samples:
            torsion = _yarn_torsion(obs, dims, speed)
            speed = speed/np.sqrt(1.+torsion**2)
            source = patch_excitation(speed, fibre, width, sr, obs.seed)
        power = power*speed/(speed+cell*10)
    band = (corner/12, corner*.75)
    porosity = 1.-material.porosity_fibrous
    efficiency = surface_radiation_efficiency(
        material, width*dims[0], min(dims), corner) * porosity / 3
    if sub == "yarn_creak":
        efficiency *= material.porosity_fibrous**2
    return band, efficiency, source, None, power


def _yarn_torsion(obs, dims, speed):
    """RMS rim speed over a circular fibre cross-section."""
    return np.minimum(1., obs.angular_speed_48k*min(dims)/2/(speed+1.e-12))


def _band_dough(material, source, power, cell, dims):
    """Wet viscoelastic sheet with a thin moving skin."""
    corner = material.wave_speed_m_s/(2*math.pi*math.sqrt(cell*dims[0]))
    band = (corner/6, corner*1.4)
    efficiency = surface_radiation_efficiency(
        material, math.prod(dims[:2]), min(dims), corner) / 3
    return band, efficiency, source, None, power


def _band_wood_fan(source, power, stock):
    """Air loss in pleated wood leaves."""
    band = (450./math.sqrt(stock), 2700./math.sqrt(stock))
    return band, None, source, None, power


def _band_cardboard(obs, material, source, power, speed, width, grain, sr):
    """Irreversible cellulose microfolds across an advancing crease."""
    gauge = sheet_gauge(obs, material)
    pitch = math.sqrt(gauge*width)*grain**.25
    source = patch_excitation(speed, pitch, width, sr, obs.seed)
    flex = gauge*material.wave_speed_m_s/math.sqrt(12*(1-material.poisson**2))
    corner = math.pi*flex/(2*(2*pitch)**2)
    band = (corner*.20, corner*1.35)
    efficiency = surface_radiation_efficiency(
        material, width*pitch, gauge, corner) / 4
    return band, efficiency, source, None, power


def _band_crisp(obs, material, sub, source, power, cell, props, sr):
    """Pressurized cell clusters or a wet knife sweep."""
    span = min(obs.specimen_dims_m or (cell,))
    area = max(cell*span, cell*cell)
    efficiency = surface_radiation_efficiency(
        material, area, span, 3000.0)
    if sub != "crisp_fruit_slice":
        return (550., 2200.), efficiency, source, None, power
    # Cluster area costs Gc*A; the blade flank couples neighbouring cells.
    sections = props.get("cut_sections_m") or [(0., .04)]
    cluster = math.sqrt(cell*(sections[0][1]-sections[0][0])/2)
    rate = power/(material.fracture_energy_j_m2*cluster**2)
    arrivals = asperity_excitation(rate, 1., sr, obs.seed+1)
    wet_shear = .28*band_filter(source*np.sqrt(power), (650., 2600.), sr)
    return (1500., 5500.), efficiency, .96*arrivals, wet_shear, power


def _band_velcro(obs, material, source, power, speed, cell, width, stock, sr):
    """Cantilever-like hooks releasing in groups along the peel front."""
    pitch = cell*stock
    source = patch_excitation(speed, pitch, width, sr, obs.seed)
    band = (1100./stock, 5700./stock)
    efficiency = surface_radiation_efficiency(
        material, width*pitch, min(obs.specimen_dims_m or (pitch,)), 2500/stock)
    return band, efficiency / 2, source, None, power


def _band_wood_cleave(source, power, grain):
    """Sliding wedge flanks radiating recoverable longitudinal strain."""
    return (320./grain, 1800./grain), None, source, None, power


def _deform_envelope(sub, power, sr):
    """Causal pressure envelope, relaxed for foam compression."""
    envelope = np.sqrt(power)
    if sub == "open_cell_foam":
        alpha = -math.expm1(-1/(sr*.012))
        envelope = lfilter([alpha], [1., alpha-1.], envelope)
    return envelope
