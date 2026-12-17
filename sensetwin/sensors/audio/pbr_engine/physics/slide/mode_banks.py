"""Slide plan stage: mode banks and envelope cutoffs."""
from __future__ import annotations

import math
import numpy as np

from ...core.constants import AIR_IMPEDANCE, C_AIR, PI, RHO_AIR
from ..body import compile_body_resonator
from ..modal.plate import _plate_scale
from .fields import _slide_plate_efficiency
from .mode_lateral import _elastic_shares, _free_block_moment, _lateral_banks


def _porous_cutoff(state):
    """Porous frame compliance slows the summit renewal speed."""
    high = state.mat_a.porosity_fibrous >= state.mat_b.porosity_fibrous
    texture_mat = state.mat_a if high else state.mat_b
    state.strip = texture_mat.scrape_strip
    frame_compliance = 3 * (1 - 2 * texture_mat.poisson) / texture_mat.youngs_pa
    pore_bulk = 1 / (
        state.pore / (RHO_AIR * C_AIR ** 2)
        + (1 - state.pore) * frame_compliance
    )
    pore_speed = math.sqrt(pore_bulk / texture_mat.density_kg_m3)
    width = 2 * math.sqrt(texture_mat.surface_roughness_m * state.patch)
    state.cutoff = min(8500.0, pore_speed / (2 * PI * width))
    state.corner_ratio = 0.5


def _blade_cutoff(state):
    """Contact renews across a summit rather than the full blade edge."""
    if state.mat_a.category == "stone":
        state.strip = state.mat_a.scrape_strip
    denom = math.hypot(state.patch, state.rough / 2)
    state.cutoff = min(8500.0, state.speed_scale / (2 * PI * denom))
    if state.mat_a.category == "metal":
        dims = state.geom_a.dims_m
        if state.geom_a.shape == "flat_table":
            width = max(dims)
        else:
            width = sorted(dims)[1]
        state.cutoff = min(state.cutoff, C_AIR / (2 * width))
    state.corner_ratio = 0.5


def _guided_cutoff(state):
    """A guided tool also drives the receiver normal to the mean surface."""
    if state.pore > 0.5:
        _porous_cutoff(state)
    elif state.geom_a.contact_radius_m is not None:
        _blade_cutoff(state)
    else:
        denom = math.hypot(state.rough, state.patch / 2)
        state.cutoff = min(8500.0, state.speed_scale / (2 * PI * denom))
        state.corner_ratio = state.bump_slope / 2.0


def _contact_damped_cutoff(state):
    """A smooth contact dashpot caps the port corner frequency."""
    if not (state.smooth_patch and state.contact_kd and state.contact_kd > 0.0):
        return
    radius = state.geom_a.contact_radius_m or min(state.geom_a.dims_m) / 2.0
    k_t = (6.0 * (state.e_star ** 2) * radius * state.load_eff) ** (1.0 / 3.0)
    f_d = k_t / (2.0 * PI * state.contact_kd)
    if f_d > 0.0:
        state.cutoff = 1.0 / math.hypot(1.0 / state.cutoff, 1.0 / f_d)


def _shell_flexural(state):
    """Normal point mobility of the curved wall, bending plus membrane."""
    state.h = state.geom_b.wall_thickness_m or state.geom_b.dims_m[2]
    state.omega = 2 * PI * state.bank.frequency_hz
    dims = state.geom_b.dims_m
    state.cap_radius = (dims[0] ** 2 + dims[1] ** 2) / (2 * dims[1])
    stiffness = state.mat_b.youngs_pa * state.h * (state.h / state.cap_radius)
    plate_scale = _plate_scale(state.mat_b, state.h)
    mass_reactance = 8 * state.mat_b.density_kg_m3 * state.h * plate_scale
    state.impedance = np.hypot(mass_reactance, stiffness / state.omega)
    state.area = state.geom_b.area_m2 / 4
    state.ka = state.omega * math.sqrt(state.area / PI) / C_AIR
    resistance = getattr(state.bank, "radiation_resistance", None)
    if resistance is None:
        air = AIR_IMPEDANCE * state.area * state.ka ** 2 / (
            4 * (1 + state.ka ** 2))
    else:
        air = np.asarray(resistance, dtype=float)
    state.air = air
    state.transmission = 4 * air * state.impedance
    state.transmission /= (air + state.impedance) ** 2
    detune = 1 + (state.bank.frequency_hz / state.cutoff) ** 4
    weights = state.bank.radiation_magnitude ** 2 / detune
    weighted = float(np.dot(weights, state.transmission))
    total = max(float(weights.sum()), 1.0e-30)
    state.flexural = (1 - state.local) * weighted / total


def _receiver_bank(state):
    """Compile the receiver bank and its flat-panel flexural share."""
    load = None
    if state.geom_b.is_static and state.mat_b.category == "elastomer":
        load = (state.geom_a, state.mat_a)
    state.bank = compile_body_resonator(
        state.mat_b,
        state.geom_b,
        state.support_table,
        contact_load=load,
    )
    state.flexural = 0.0
    labels = state.bank.labels
    radiates = bool(state.bank.bending_modes.any())
    shears = state.rolling and "pad_shear" in labels
    if state.is_flat_receiver and (radiates or shears):
        state.flexural = (1 - state.local) * _slide_plate_efficiency(
            state.mat_b,
            state.geom_b,
            state.cutoff,
        )
    shell = state.geom_b.shape == "thin_bowl_shell"
    if state.rolling and shell and len(state.bank.frequency_hz):
        _shell_flexural(state)



def _stage_mode_banks(state):
    """Build the slide mode banks and profiles."""
    if state.guided:
        _guided_cutoff(state)
    _contact_damped_cutoff(state)
    state.pressure_corner = state.cutoff * state.corner_ratio
    _receiver_bank(state)
    _lateral_banks(state)
    _free_block_moment(state)
    _elastic_shares(state)
