"""Slide plan stage: slider, blade and elastic work shares."""
from __future__ import annotations

import math
from dataclasses import replace

import numpy as np

from ...core.constants import (
    AIR_IMPEDANCE,
    AUDIO_BAND_HZ,
    PI,
)
from ..bank import ModalBank
from ..body import compile_body_resonator
from ..faces import aperture, disk_piston
from ..listener import (
    BodyRadiationGroup,
    BodyRadiationSource,
    combine_radiation_sources,
)
from ..modal.plate import _plate_scale
from .fields import _slide_plate_efficiency


def _slider_conductance(mat, geom, modes):
    """Piston conductance of one port, zero when it has no free modes."""
    if not len(modes.frequency_hz):
        return 0.0
    h = geom.wall_thickness_m or min(geom.dims_m)
    impedance = 8 * mat.density_kg_m3 * h * _plate_scale(mat, h)
    return AIR_IMPEDANCE * geom.area_m2 / impedance


def _contact_compliance_bank(state):
    """Short stiff stock still rocks on the tangent stiffness of summits."""
    stiffness = 2 * state.e_star * state.patch
    omega = math.sqrt(stiffness / state.geom_a.mass_kg)
    state.omega = omega
    hz = omega / (2 * PI)
    eta = state.stock.loss_factor_eta
    eta += (state.contact_kd or 0.0) / (state.geom_a.mass_kg * omega)
    if not (0 < hz < AUDIO_BAND_HZ and 0 < eta < 2):
        return state.slider
    mass = state.geom_a.mass_kg
    radius = math.sqrt(state.geom_a.area_m2 / PI)
    face_aperture = aperture(disk_piston(radius), [((), hz, mass)])
    gain = face_aperture.gain_modal()
    source = BodyRadiationSource((BodyRadiationGroup(
        aperture=face_aperture,
        indices=(0,),
        frequencies=(hz,),
        masses=(mass,),
    ),), 1)
    return ModalBank(
        np.array([hz]),
        np.array([math.log(1000) / (PI * hz * eta)]),
        np.array([mass]),
        gain * math.sqrt(mass),
        np.ones((1, 1)),
        ("contact_compliance",),
        np.array([eta]),
        radiation_source=source,
    )


def _slider_shape(state):
    """A slender block is flattened to the plate it actually slides on."""
    shape = state.geom_a
    dims = state.geom_a.dims_m
    if state.geom_a.shape == "solid_block" and min(dims) < max(dims) / 4:
        shape = replace(
            state.geom_a,
            shape="flat_plate",
            dims_m=tuple(sorted(dims, reverse=True)),
        )
    return shape


def _slider_bank(state):
    """Equal traction at both ports, shared by average point mobility."""
    shape = _slider_shape(state)
    factors = abs(state.bank.per_event_pickup_gains[0])
    gains = state.bank.radiation_gain * factors
    state.bank = replace(
        state.bank, radiation_gain=gains,
        radiation_resistance=_scaled_resistance(state.bank, factors),
        radiation_source=_scaled_radiation_source(
            state.bank.radiation_source, factors))
    state.stock = state.slider_material or state.mat_a
    state.slider_shape = replace(
        shape,
        material=state.stock.name,
        material_prior=state.stock,
    )
    state.slider = compile_body_resonator(state.stock, state.slider_shape)
    if not len(state.slider.frequency_hz):
        state.slider = _contact_compliance_bank(state)
    ga = _slider_conductance(state.stock, state.slider_shape, state.slider)
    gb = _slider_conductance(state.mat_b, state.geom_b, state.bank)
    total = 1 + ga + gb
    state.slider_eff = ga / total
    state.flexural = min(1 - state.local, max(state.flexural, gb / total))
    state.slider_eff = min(state.slider_eff, 1 - state.local - state.flexural)


def _scaled_radiation_source(source, scale):
    """Scale an optional projector without branching in plan stages."""
    return source.with_scale(scale) if source is not None else None


def _scaled_resistance(bank, scale):
    """Keep radiated power and damping consistent with projected gain."""
    resistance = bank.radiation_resistance
    if resistance is None:
        return None
    return np.asarray(resistance, dtype=float) * scale ** 2


def _face_gains(face, efficiency):
    magnitude = face.radiation_magnitude
    return (math.sqrt(efficiency) * face.radiation_gain
            / max(float(magnitude.sum()), 1.0e-15))


def _face_resistance(face, efficiency):
    """Radiation resistance after the same aperture share as pressure."""
    resistance = face.radiation_resistance
    if resistance is None:
        return None
    scale = efficiency / max(float(face.radiation_magnitude.sum()), 1e-15)**2
    return np.asarray(resistance, dtype=float) * scale


def _is_guided_blade(state):
    return bool(
        state.guided
        and state.geom_a.contact_radius_m
        and state.mat_a.category == "metal"
    )


def _blade_bank(state):
    """A guided metal blade radiates through its own plate modes."""
    blade = replace(state.geom_a, shape="flat_plate")
    blade_bank = compile_body_resonator(state.mat_a, blade)
    available = 1 - state.local - state.flexural
    blade_eff = available * _slide_plate_efficiency(
        state.mat_a,
        blade,
        state.cutoff,
    )
    if not len(blade_bank.frequency_hz) or blade_eff <= 0.0:
        return
    bank = state.bank
    # Keep physical work separate from the normalized pressure mix.
    state.edge_resistance = np.r_[
        bank.radiation_resistance, blade_bank.radiation_resistance
    ]
    receiver_scale = math.sqrt(state.flexural) / max(
        float(bank.radiation_magnitude.sum()), 1.0e-15)
    blade_scale = math.sqrt(blade_eff) / max(
        float(blade_bank.radiation_magnitude.sum()), 1.0e-15)
    source = combine_radiation_sources(
        _scaled_radiation_source(bank.radiation_source, receiver_scale),
        _scaled_radiation_source(blade_bank.radiation_source, blade_scale),
    )
    state.bank = ModalBank(
        np.r_[bank.frequency_hz, blade_bank.frequency_hz],
        np.r_[bank.rt60_s, blade_bank.rt60_s],
        np.r_[bank.mass_kg, blade_bank.mass_kg],
        np.r_[
            _face_gains(bank, state.flexural),
            _face_gains(blade_bank, blade_eff),
        ],
        np.column_stack(
            (bank.per_event_pickup_gains, blade_bank.per_event_pickup_gains)
        ),
        bank.labels + blade_bank.labels,
        np.r_[bank.loss_eta, blade_bank.loss_eta],
        radiation_resistance=_joined_resistance(
            bank, blade_bank, state.flexural, blade_eff),
        radiation_source=source,
    )
    state.flexural += blade_eff


def _joined_resistance(first, second, first_share, second_share):
    missing = (first.radiation_resistance is None
               or second.radiation_resistance is None)
    if missing:
        return None
    return np.r_[_face_resistance(first, first_share),
                 _face_resistance(second, second_share)]


def _lateral_banks(state):
    """Choose between the smooth-patch slider and the guided blade bank."""
    state.edge_resistance = None
    state.slider = None
    state.slider_eff = 0.0
    if state.smooth_patch:
        _slider_bank(state)
    elif _is_guided_blade(state):
        _blade_bank(state)


def _free_block_moment(state):
    """A free block's top-face traction bends the receiver plate."""
    state.free_block = (
        not state.guided
        and not state.rolling
        and state.geom_a.shape == "solid_block"
        and state.geom_b.shape == "flat_table"
    )
    if not (state.free_block and state.bank.plate_wavenumbers is not None):
        return
    plate = state.bank.bending_modes
    kx, ky = state.bank.plate_wavenumbers[plate].T
    length, width = state.geom_a.dims_m[:2]
    state.h = state.geom_b.wall_thickness_m or state.geom_b.dims_m[2]
    state.slope = state.rough * math.sqrt(2 / (length * width))
    footprint = np.abs(
        np.sinc(kx * length / (2 * PI)) * np.sinc(ky * width / (2 * PI))
    )
    wobble = np.hypot(state.slope, state.h * np.hypot(kx, ky) / math.sqrt(8))
    projection = np.minimum(1.0, footprint * wobble)
    detune = 1 + (state.bank.frequency_hz[plate] / state.cutoff) ** 8
    weights = state.bank.radiation_magnitude[plate] ** 2 / detune
    if weights.any():
        state.flexural *= float(weights @ projection ** 2 / weights.sum())
    else:
        state.flexural *= 0.0
    gains = state.bank.radiation_gain.copy()
    factors = np.ones(len(gains))
    factors[plate] = projection
    gains[plate] *= projection
    state.bank = replace(
        state.bank, radiation_gain=gains,
        radiation_resistance=_scaled_resistance(state.bank, factors),
        radiation_source=_scaled_radiation_source(
            state.bank.radiation_source, factors))


def elastic_work_share(first, second):
    """Fraction of total tangential work available after bristle release."""
    stick = first.mu_static * second.mu_static
    slip = first.mu_dynamic * second.mu_dynamic
    ratio = math.sqrt(slip / stick)
    release = max(0.0, 1 - ratio ** 2)
    losses = max(first.loss_factor_eta, second.loss_factor_eta)
    return release / (release + 2 * ratio) * math.exp(-PI * losses)


def _elastic_shares(state):
    """Split transmitted work between elastic release and friction loss."""
    state.transmission = state.local + state.flexural + state.slider_eff
    state.elastic_share = elastic_work_share(state.mat_a, state.mat_b)
    if state.rolling:
        state.elastic_share *= state.rolling_fraction
    elif state.guided:
        normal_share = state.bump_slope ** 2
        state.elastic_share += (1 - state.elastic_share) * normal_share
    state.rt_bank = state.bank.rt60_s
