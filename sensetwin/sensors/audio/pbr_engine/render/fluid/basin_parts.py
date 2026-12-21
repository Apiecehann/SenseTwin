"""Fluid basin submode scales and statistical sources."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ...core.constants import AIR_IMPEDANCE, SR
from ...core.observation import CausalSceneObservation
from ...material.si.catalog import resolve_si_material
from ..kernels.fluid import (
    _valid_input,
    air_column_noise,
    entrained_bubbles,
    surface_bubbles,
)
from ..kernels.modes import band_filter

_JET_MODES = {"pour", "fill", "shake_pour"}
_GENTLE_MODES = {
    "slosh",
    "stir",
    "wall_stir",
    "surface_slap",
    "liquid_impact",
    "object_drop",
}


@dataclass(frozen=True)
class _FluidScales:
    visc: float
    liquid: Any
    rho: float
    sigma: float
    capillary: float
    oh_rel: float
    lo: float
    hi: float
    exponent: float
    rise: float
    mobility: float


@dataclass
class _BasinRun:
    obs: CausalSceneObservation
    s: _FluidScales
    jet: bool
    gentle: bool
    zero: np.ndarray
    power: np.ndarray
    aux: np.ndarray
    drops: list = field(default_factory=list)
    rate: np.ndarray | None = None
    wall: float = 1.0
    cup_mix: float = 0.0
    cutoff: float = 0.0
    transfer: float = 0.0
    scale: float = 0.0
    noise: np.ndarray | None = None


def _fluid_scales(obs):
    """Capillary length, relative Ohnesorge number and cavity band."""
    visc = max(obs.viscosity_cst, 0.05)
    liquid = resolve_si_material(obs.primary_material)
    if not liquid.surface_tension_n_m:
        liquid = resolve_si_material("clear_water")
    rho = liquid.density_kg_m3
    sigma = liquid.surface_tension_n_m
    capillary = math.sqrt(sigma / (rho * 9.81))
    oh_rel = visc * math.sqrt(
        (rho / 998.0) * (0.0728 / sigma) * (0.002727 / capillary)
    )
    size = capillary * np.clip(oh_rel ** 0.60, 0.45, 3.8)
    head = rho * 9.81 * (obs.jet_fall_m or 0.0)
    size *= (101325 / (101325 + head)) ** (1 / 4.2)
    return _FluidScales(
        visc=visc,
        liquid=liquid,
        rho=rho,
        sigma=sigma,
        capillary=capillary,
        oh_rel=oh_rel,
        lo=0.27 * size,
        hi=1.38 * size,
        exponent=1 + 1.2 / (1 + oh_rel * 0.5),
        rise=0.30 / (1 + 0.55 * oh_rel),
        mobility=1 / (1 + oh_rel),
    )


def _power(values, zero):
    if not len(values):
        return zero
    power = np.asarray(values, dtype=float)
    if power.shape != zero.shape:
        raise ValueError("Expected sample-aligned fluid power")
    _valid_input(power, "power")
    return power


def _basin_run(obs, s):
    zero = np.zeros(obs.n_samples)
    power = _power(obs.power_w_48k, zero)
    aux = _power(obs.aux_power_w_48k, zero)
    return _BasinRun(
        obs=obs,
        s=s,
        jet=obs.fluid_submode in _JET_MODES,
        gentle=obs.fluid_submode in _GENTLE_MODES,
        zero=zero,
        power=power,
        aux=aux,
    )


def _basin_cavities(run):
    """Reserve discrete event intervals before sampling the two bands."""
    obs = run.obs
    _valid_input(obs.bubble_rate_48k, "bubble rate")
    rate = np.minimum(obs.bubble_rate_48k, 420.)
    run.rate = rate if len(rate) else run.zero
    if len(rate):
        _mask_events(obs, rate)
        _populate(run, rate)


def _mask_events(obs, rate):
    if len(rate) != obs.n_samples:
        raise ValueError("Expected sample-aligned bubble rate")
    for event in obs.events:
        at = max(0, math.ceil(event.time_s * SR))
        rate[at:at + round(0.045 * SR)] = 0.0


def _populate(run, rate):
    obs = run.obs
    rate *= 1.0 if run.jet else 0.035
    run.drops += entrained_bubbles(
        rate,
        run.power,
        run.s.lo,
        run.s.hi,
        run.s.exponent,
        0.19,
        obs.seed ^ 0x29,
        SR,
        run.s.rho,
        run.s.visc,
    )
    if run.jet:
        fast = 2 * run.s.mobility
        run.drops += entrained_bubbles(
            rate * fast ** 2,
            run.power,
            0.46 * run.s.lo,
            0.44 * run.s.hi,
            run.s.exponent,
            0.10 * fast ** 2,
            obs.seed ^ 0x39,
            SR,
            run.s.rho,
            run.s.visc,
        )


def _basin_wall(mix, run):
    """Wall coupling, cup mix and the calibration of the native voice."""
    obs = run.obs
    run.wall = math.sqrt(mix._fluid_wall_coupling(obs))
    run.cup_mix = obs.vessel_cup_mix
    if obs.fluid_submode == "slosh":
        fill0 = 0.5
        if len(obs.fill_fraction_48k):
            fill0 = obs.fill_fraction_48k[0]
        depth = obs.vessel_height_m * (fill0 or 0.5)
        run.cup_mix = 2 * depth / (2 * depth + obs.vessel_radius_m)
    run.transfer = math.sqrt(AIR_IMPEDANCE / (4 * math.pi))
    run.cutoff = min(0.43 * SR, 7300 * (2 * run.s.mobility) ** 1.65)
    run.noise = np.random.default_rng(obs.seed ^ 0x4F).uniform(
        -math.sqrt(3),
        math.sqrt(3),
        obs.n_samples,
    )
    z = math.sqrt(run.s.rho * run.s.liquid.bulk_modulus_pa)
    transmission = 4 * z * AIR_IMPEDANCE / (z + AIR_IMPEDANCE) ** 2
    run.scale = run.transfer * math.sqrt(transmission)


def _basin_native(mix, run):
    """The native basin voice: power, bubble band and cup coupling."""
    obs, s = run.obs, run.s
    power, shear = run.zero, 0.
    if run.jet:
        power, shear = run.power, mix.shear_source * .52
    return mix._call_fluid_c(
        power_w=power,
        aux_power_w=run.zero,
        flow_mod=obs.flow_mod_48k,
        bubble_rate_hz=run.zero,
        fill_fraction=obs.fill_fraction_48k,
        min_r=s.lo,
        max_r=s.hi,
        exp_r=s.exponent,
        rise_f=s.rise,
        visc_cst=s.visc,
        shear_g=shear,
        bub_g=mix.bubble_source,
        cup_h_m=obs.vessel_height_m,
        cup_r_m=obs.vessel_radius_m,
        cup_q=(5.4 if run.jet else 3.2) * run.wall,
        cup_mix=run.cup_mix * run.wall,
        droplet_events=run.drops,
        seed=obs.seed,
        n_samples=obs.n_samples,
    )


def _basin_spray(run):
    """Open-jet spray, milk glugs and the fill air-column resonance."""
    obs, s = run.obs, run.s
    out = run.zero.copy()
    fast = 2 * run.s.mobility
    if not run.jet:
        return out
    milky_jet = s.liquid.name == "milk_liquid"
    if milky_jet:
        glugs = surface_bubbles(
            run.power,
            run.rate,
            s.capillary * 1.25,
            s.rho,
            s.visc,
            obs.seed + 7,
            SR,
        )
        out += 2.6 * run.scale * glugs
    spray = band_filter(run.noise, (0.16 * run.cutoff, run.cutoff), SR)
    out += run.scale * np.sqrt(run.power) * spray * fast ** 2
    return _column(run, out)


def _column(run, out):
    obs = run.obs
    if obs.fluid_submode == "fill" and len(obs.fill_fraction_48k):
        resonant = air_column_noise(
            run.noise * np.sqrt(run.power),
            obs.fill_fraction_48k,
            obs.vessel_height_m,
            obs.vessel_radius_m,
            10.0,
            SR,
        )
        out += 2.5 * run.scale * resonant
    return out


def _basin_meta(obs, s, film_count):
    sub = obs.fluid_submode
    mechanism = "fluid_slap" if sub == "surface_slap" else "fluid_" + sub
    return {
        "mechanism": mechanism,
        "viscosity_cst": s.visc,
        "droplets_count": len(obs.droplet_events) + film_count,
        "events_count": len(obs.events),
    }
