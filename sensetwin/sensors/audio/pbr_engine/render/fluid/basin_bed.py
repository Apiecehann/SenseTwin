"""Fluid basin bed noise and capillary pops."""
from __future__ import annotations

import math

import numpy as np

from ...core.constants import SR
from ..kernels.fluid import surface_bubbles
from ..kernels.modes import band_filter

def _surface_pops(run, bed, lap, coupling, lubricated):
    """Enclosed creamy pops on the basin surface."""
    obs, s = run.obs, run.s
    sub = obs.fluid_submode
    enclosed = sub == "shake_pour"
    creamy = lubricated or sub == "wall_stir" or enclosed
    radius = s.capillary * (1.5 if creamy else 0.76)
    radius *= max(1.0, (s.visc / 3) ** 0.28)
    coupling /= max(1.0, (s.visc / 3) ** 0.25)
    frequency = math.sqrt(3 * 1.4 * 101325 / s.rho) / (2 * math.pi * radius)
    ripple = band_filter(
        run.noise,
        (0.55 * frequency, 1.7 * frequency),
        SR,
    )
    ceiling = 65.0 if enclosed else 100.0
    ceiling_rate = ceiling * np.sqrt(bed) * math.sqrt(run.s.mobility)
    rate_hz = np.minimum(45.0, ceiling_rate)
    pops = surface_bubbles(
        bed,
        rate_hz,
        radius,
        s.rho,
        s.visc,
        obs.seed + 5,
        SR,
    )
    lap = 0.55 * lap + 0.55 * ripple
    if sub == "surface_slap":
        lap += 0.7 * ripple
    return 0.70 * run.scale * pops * coupling, lap, coupling


def _basin_bed(run):
    """Lubricated and wall-stir surface noise, plus capillary pops."""
    obs = run.obs
    sub = obs.fluid_submode
    bed = run.power if run.gentle else run.aux
    if not np.any(bed):
        return run.zero
    upper = (850.0 if sub == "stir" else 650.0) * math.sqrt(2 * run.s.mobility)
    lap = band_filter(run.noise, (120.0, max(230.0, upper)), SR)
    silicone = obs.source_body_material == "silicone"
    lubricated = sub in {"stir", "wall_stir"} and silicone
    coupling = 1.0
    if sub == "slosh":
        coupling = math.sqrt(1 - run.cup_mix + run.cup_mix * run.wall ** 2)
    if sub == "object_drop":
        depth = 0.5 * min(obs.specimen_dims_m or (0.043,))
        coupling *= math.exp(-math.pi * depth / obs.vessel_radius_m)
    if lubricated or sub == "wall_stir":
        coupling *= 0.45
    milky_jet = run.jet and run.s.liquid.name == "milk_liquid"
    pops = sub in {"stir", "wall_stir", "surface_slap"}
    enclosed = milky_jet and sub == "shake_pour"
    extra = run.zero.copy()
    if pops or enclosed:
        added, lap, coupling = _surface_pops(
            run,
            bed,
            lap,
            coupling,
            lubricated,
        )
        extra += added
    return extra + run.scale * np.sqrt(bed) * lap * coupling
