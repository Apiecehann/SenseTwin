"""Slide plan stages: contact fields and pressure shares."""
from __future__ import annotations

import math

import numpy as np
from dataclasses import replace

from ...core.constants import AIR_IMPEDANCE, C_AIR, PI
from ..contact import _contact_radius, reduced_modulus


def _validate_contact(state):
    if state.contact_kd is not None:
        if not math.isfinite(state.contact_kd) or state.contact_kd < 0.0:
            raise ValueError("Invalid slide contact dashpot")
    if state.preload_n is not None:
        if not math.isfinite(state.preload_n) or state.preload_n < 0.0:
            raise ValueError("Invalid slide preload")


def _contact_moduli(state):
    """Isotropic contact modulus, impedance and acoustic coupling."""
    state.rough = math.hypot(
        state.mat_a.surface_roughness_m,
        state.mat_b.surface_roughness_m,
    )
    if state.contact_mu is None:
        state.mu = math.sqrt(state.mat_a.mu_dynamic * state.mat_b.mu_dynamic)
    else:
        state.mu = max(0.0, float(state.contact_mu))
    state.e_star = reduced_modulus(state.mat_a, state.mat_b)
    density = math.sqrt(state.mat_a.density_kg_m3 * state.mat_b.density_kg_m3)
    state.impedance = math.sqrt(state.e_star * density)
    mismatch = (AIR_IMPEDANCE + state.impedance) ** 2
    state.local = 4 * AIR_IMPEDANCE * state.impedance / mismatch
    state.pore = max(
        state.mat_a.porosity_fibrous,
        state.mat_b.porosity_fibrous,
    )


def _contact_patch(state):
    """Hertz patch under the effective preload."""
    state.length = max(state.geom_b.dims_m[:2])
    if state.preload_n is not None and state.preload_n > 0.0:
        state.load_eff = state.preload_n
    else:
        state.load_eff = state.geom_a.mass_kg * 9.81
    state.radius = _contact_radius(state.geom_a, state.geom_b)
    hertz = (3 * state.load_eff * state.radius / (4 * state.e_star)) ** (1 / 3)
    state.patch = min(hertz, state.geom_a.radius_m, state.geom_b.radius_m)


def _renewal_scale(state):
    """Contact renewal speed and its corner frequency."""
    if state.rolling:
        span = math.sqrt(state.geom_a.radius_m * state.length)
    else:
        span = state.length
    state.speed_scale = math.sqrt(9.81 * span)
    state.is_flat_receiver = state.geom_b.shape in {"flat_table", "flat_plate"}
    spatial_scale = 2 * state.patch
    denom = 2 * PI * math.hypot(state.rough, spatial_scale)
    corner = state.speed_scale / denom
    state.cutoff = min(8500.0, corner)
    state.rolling_fraction = 1 / 3 if state.rolling else 1.0


def _texture_fields(state):
    state.bump_slope = state.rough / math.hypot(state.patch, state.rough)
    state.strip = state.mat_b.scrape_strip or state.mat_a.scrape_strip
    state.corner_ratio = 0.5 if state.rolling else 0.0


def _stage_contact_fields(state):
    """Resolve contact, pore and patch fields."""
    _validate_contact(state)
    _contact_moduli(state)
    _contact_patch(state)
    _renewal_scale(state)
    _texture_fields(state)


def _patch_transit(state):
    """Patch transit is an amplitude correlation time."""
    transit = min(state.geom_a.dims_m[:2]) / math.sqrt(9.81 * state.length)
    if state.smooth_patch:
        transit *= math.log(1000.0)
    return transit


def _bank_decay(state):
    """Shorten the bank decay by patch transit and porous-frame loss."""
    if len(state.rt_bank):
        rate = 1.0 / state.rt_bank
        state.rt_bank = 1.0 / (rate + 1.0 / _patch_transit(state))
    state.radiating_fraction = 1 - state.pore
    if not (state.guided and state.pore > 0.5):
        return
    loss = max(state.mat_a.loss_factor_eta, state.mat_b.loss_factor_eta)
    if len(state.rt_bank):
        pore = PI * state.bank.frequency_hz * state.pore * loss
        state.rt_bank = 1.0 / (1.0 / state.rt_bank + pore / math.log(1000))


def _dashpot_decay(state):
    """Refer the solver dashpot to modal coordinates."""
    if not (state.contact_kd and state.contact_kd > 0.0 and len(state.rt_bank)):
        return
    damping = state.contact_kd
    if state.smooth_patch:
        damping = damping * state.bank.per_event_pickup_gains[0] ** 2
    rate = math.log(1000.0) / state.rt_bank
    rate = rate + damping / (2.0 * state.bank.mass_kg)
    state.rt_bank = math.log(1000.0) / rate


def _rebuild_bank(state):
    """Fold the resolved decays and loss factors back into the bank."""
    if len(state.bank.frequency_hz):
        eta = np.log(1000.0) / (PI * state.bank.frequency_hz * state.rt_bank)
    else:
        eta = state.bank.loss_eta
    state.bank = replace(state.bank, rt60_s=state.rt_bank, loss_eta=eta)


def _radiating_fraction(state):
    """Raise the radiated share for edge blades and open porous frames."""
    state.radiating_fraction = 1 - state.pore
    if not state.guided:
        return
    losses = max(state.mat_a.loss_factor_eta, state.mat_b.loss_factor_eta)
    if state.pore > 0.5:
        leak = state.pore * math.exp(-PI * losses)
        state.radiating_fraction = math.hypot(1 - state.pore, leak)
    blade_edge = (
        state.mat_a.category == "metal"
        and state.geom_a.contact_radius_m is not None
        and state.geom_a.contact_radius_m <= 0.005
        and state.geom_a.shape != "flat_table"
    )
    porous_soft = state.mat_a.category == "porous_soft" and state.pore > 0.5
    if blade_edge or porous_soft:
        state.radiating_fraction *= math.sqrt(2 * PI)


def _tangential_work(state):
    """Tangential work plus the lifting contribution on thick stock."""
    work = state.transmission * state.elastic_share
    if state.rolling:
        return work
    if not (state.geom_a.shape == state.geom_b.shape == "solid_block"):
        return work
    mass = state.geom_a.mass_kg
    state.omega = math.sqrt(2 * state.e_star * state.patch / mass)
    state.area = state.geom_a.area_m2
    state.ka = state.omega * state.geom_a.radius_m / C_AIR
    reactance = 1 + state.ka ** 2
    resistance = AIR_IMPEDANCE * state.area * state.ka ** 2 / reactance
    losses = state.mat_a.loss_factor_eta + state.mat_b.loss_factor_eta
    loss = mass * state.omega * losses
    damping = state.contact_kd or 0.0
    share = state.bump_slope ** 2
    normal_work = share * resistance / (resistance + loss + damping)
    return work + (1 - state.elastic_share) * normal_work


def _pressure_amplitudes(state, work):
    """Tangential and normal pressure amplitudes at the contact port."""
    tangential = math.sqrt(AIR_IMPEDANCE * work / (4 * PI))
    state.p_tang = tangential * state.radiating_fraction
    radius = state.roll_radius_m
    if radius is None:
        radius = state.geom_a.contact_radius_m
    if radius is None:
        radius = state.geom_a.radius_m
    state.r_roll = float(radius)
    summit_slope = min(state.bump_slope, state.rough / (4 * state.r_roll))
    friction = max(0.0, state.rolling_friction_m or 0.0)
    state.r_slope = math.hypot(summit_slope, friction / state.r_roll)
    losses = max(state.mat_a.loss_factor_eta, state.mat_b.loss_factor_eta)
    state.recoverable = math.exp(-PI * losses)
    elastic_arm = state.patch * state.bump_slope
    coherent = elastic_arm / max(math.hypot(elastic_arm, friction), 1e-15)
    buried = state.patch ** 2 / state.r_roll
    relief = state.rough / math.hypot(state.rough, buried)
    state.normal_transfer = coherent ** 2 * state.recoverable * relief
    if state.rolling:
        factor = AIR_IMPEDANCE * state.flexural * state.normal_transfer
        state.p_norm = state.radiating_fraction * math.sqrt(factor / (2 * PI))
    else:
        state.p_norm = 0.0


def _stage_pressure_shares(state):
    """Resolve pressure shares and radiation split."""
    _bank_decay(state)
    _dashpot_decay(state)
    _rebuild_bank(state)
    _radiating_fraction(state)
    work = _tangential_work(state)
    _pressure_amplitudes(state, work)
