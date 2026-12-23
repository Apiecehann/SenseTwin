"""Slide plan stages: shares and assembly."""
from __future__ import annotations
import math
import numpy as np
from ...core.constants import AIR_IMPEDANCE, C_AIR, PI
from dataclasses import replace
from ..contact import hertz_duration
from ..modal.plate import _plate_scale, plate_work_fraction
from .fields import CompiledSlidePlan, aperture_radiation, edge_radiation


def _edge_angle(state):
    if state.rolling:
        return state.bump_slope
    span = max(state.geom_a.dims_m) / max(state.geom_b.dims_m[:2])
    return min(1.0, span) / math.sqrt(6.0)


def _edge_pressure(state):
    efficiency = edge_radiation(
        state.bank, state.cutoff, state.edge_resistance)
    scale = math.sqrt(AIR_IMPEDANCE * efficiency / (2 * PI))
    state.edge_p = scale * _edge_angle(state)
    combined = math.hypot(state.p_tang, state.edge_p)
    if combined > 0:
        structural = state.struct_share * state.p_tang**2 + state.edge_p**2
        state.struct_share = structural / combined**2
    state.p_tang = combined
    normal = state.edge_p * math.sqrt(state.normal_transfer)
    state.p_norm = math.hypot(state.p_norm, normal) if state.rolling else 0.


def _rolling_panel(state):
    # Normal rolling work already enters the panel mechanically. The ball
    # and panel mobilities divide that work before internal and air losses
    # compete. The thin wall's bending impedance scales as gauge squared.
    state.h = state.geom_b.wall_thickness_m or state.geom_b.dims_m[2]
    z_panel = (8 * state.mat_b.density_kg_m3 * state.h
               * _plate_scale(state.mat_b, state.h))
    state.omega = 2*PI*state.cutoff
    inertance = state.geom_a.mass_kg*state.omega
    load = math.hypot(inertance, z_panel, state.omega * state.fixture_mass_kg)
    coupled = inertance**2 / load**2
    efficiency = aperture_radiation(state.bank, state.cutoff)
    extra = (1-state.flexural)*coupled*efficiency/2  # two panel faces
    work = AIR_IMPEDANCE * extra * state.normal_transfer / (2 * PI)
    extra_pressure = state.radiating_fraction * math.sqrt(work)
    state.p_norm = math.hypot(state.p_norm, extra_pressure)


def _rolling_bowl(state):
    # Energy placed in the fundamental wall motion radiates through the
    # bowl aperture. Use the participating wall mass, not the mass of a
    # block filling the bowl. The contact patch limits the incident band.
    i = np.argmin(state.bank.frequency_hz)
    m_wall = state.bank.mass_kg[i]
    matched = 4*state.geom_a.mass_kg*m_wall/(state.geom_a.mass_kg+m_wall)**2
    bandwidth = state.cutoff**2 / (
        state.cutoff**2 + state.bank.frequency_hz[i]**2)
    loss = state.omega[i] * m_wall * state.mat_b.loss_factor_eta
    air_loss = state.air[i] / (state.air[i] + loss)
    # A moving normal reaction also bends the curved wall as its line of
    # action rotates. This work need not overcome the ball's hysteretic
    # rolling moment a second time to radiate through the aperture.
    # On a spherical cap, area is uniform in cos(theta). The mean
    # squared transverse component of the unit normal is <sin²(theta)>.
    sag = state.geom_b.dims_m[1]/state.cap_radius
    turning = sag*(1-sag/3)
    extra = (1 - state.flexural) * matched * bandwidth * air_loss
    normal_eff = (state.flexural * state.normal_transfer
                  + extra * state.recoverable * turning)
    state.p_norm = state.radiating_fraction * math.sqrt(
        AIR_IMPEDANCE * normal_eff / (2 * PI))


def _rolling_pressure(state):
    panel = (state.is_flat_receiver
             and state.geom_b.support_boundary == "table_resting"
             and not state.geom_b.is_static and state.bank.bending_modes.any())
    if panel:
        _rolling_panel(state)
    elif (state.geom_b.shape == "thin_bowl_shell"
          and len(state.bank.frequency_hz)):
        _rolling_bowl(state)


def _cutting_load(state):
    blade = (state.mat_a.category == "metal"
             and state.geom_a.shape == "flat_plate"
             and state.geom_a.contact_radius_m)
    if not (state.mat_a.category == "stone" or blade):
        return
    # Roughness redirects traction through the local slope. Independent
    # cutting junctions scatter this share into broadband board motion.
    norm = max(state.mu**2 + state.bump_slope**2, 1.e-30)
    state.struct_share *= state.mu**2 / norm

    # A loaded junction sees the opposite body's point impedance through
    # the Hertz spring. Its real part damps both driven modal banks.
    def loaded_modes(modes, other, geometry, port_dashpot=0.):
        h = geometry.wall_thickness_m or min(geometry.dims_m)
        resistance = 8*other.density_kg_m3*h*_plate_scale(other, h)
        omega = 2*PI*modes.frequency_hz
        stiffness = 2 * state.e_star * state.patch
        damping = resistance / (1 + (omega * resistance / stiffness)**2)
        if port_dashpot and len(omega):
            damping += port_dashpot*modes.per_event_pickup_gains[0]**2
        eta = modes.loss_eta + damping/(modes.mass_kg*omega)
        rt = 2 * math.log(1000) / (omega * eta)
        return replace(modes, loss_eta=eta, rt60_s=rt)

    state.bank = loaded_modes(state.bank, state.stock, state.slider_shape)
    # The normal dashpot also sees motion of the tool at this port. A
    # lumped contact-compliance mode already contains its solver damping.
    compliant = "contact_compliance" in state.slider.labels
    slider_kd = 0. if compliant else state.contact_kd
    state.slider = loaded_modes(
        state.slider, state.mat_b, state.geom_b, slider_kd)


def _plate_work(state):
    h_receiver = state.geom_b.wall_thickness_m or state.geom_b.dims_m[2]
    dashpot = state.contact_kd or 0.
    if state.rolling:
        # The solver dashpot acts on normal approach. A rolling centre climbs
        # a summit of height h over a chord ~sqrt(2*R*h), so its squared
        # normal velocity is bounded by 2*h/R times the travel speed squared.
        dashpot *= min(state.bump_slope**2, 2*state.rough/state.r_roll)
    if dashpot > 0:
        return plate_work_fraction(state.mat_b, h_receiver, dashpot)
    return 1.


def _correlation(state):
    state.spacing = state.rough / max(state.bump_slope, np.finfo(float).eps)
    if state.smooth_patch and state.pore < 0.5:
        length = math.sqrt(state.rough * state.spacing)
        return float(np.clip(length, 50e-6, 300e-6)) / math.hypot(1, state.mu)
    return state.spacing * (1 - state.pore)


def _profile_pressure(state):
    partial = state.flexural + state.slider_eff
    total = state.transmission
    state.struct_share = partial / total if total > 0 else 0.
    state.edge_p = 0.0
    if state.edge_contact and len(state.bank.frequency_hz) > 0:
        _edge_pressure(state)


def _stage_profile_shares(state):
    """Resolve profile corners and structural shares."""
    _profile_pressure(state)
    if state.rolling:
        _rolling_pressure(state)
    if state.smooth_patch:
        _cutting_load(state)
    state.pw_share = _plate_work(state)
    state.corr_m = _correlation(state)


def _surface_profiles(state):
    profiles = []
    # Treat interlocking slopes on the two faces as independent. The
    # friction angle bounds each slope, and pores reduce its solid area.
    for face in (state.mat_a, state.mat_b):
        slip = max(face.mu_static**2 - face.mu_dynamic**2, 0.)
        slope = math.sqrt(slip) * (1 - face.porosity_fibrous)
        if slope > 0:
            spacing = face.surface_roughness_m / slope
            profiles.append((face.scrape_strip, slope, spacing))
    return profiles


def _smooth_share(state, click_share):
    a, b = state.mat_a, state.mat_b
    rougher = a.surface_roughness_m > b.surface_roughness_m
    state.strip = (a if rougher or a.category == "stone" else b).scrape_strip
    # RMS summit spacing and parallel contact paths are separate lengths.
    length = math.sqrt(state.rough * state.spacing) * (1 - state.pore)
    state.corr_m = math.hypot(state.rough, length)
    # Elastic unloading competes with bending. Asperities submerged by
    # the mean indentation no longer produce distinct compression pulses.
    indentation = state.patch**2/state.radius
    span = math.hypot(state.rough, indentation, state.patch)
    burst = click_share * state.rough / span
    return state.struct_share * burst / (1 + burst)


def _click_profile(state):
    m_asp = (4.0 * PI / 3.0) * state.mat_a.density_kg_m3 * (state.rough ** 3)
    speed = math.sqrt(2 * 9.81 * state.rough)
    tau_asp = hertz_duration(m_asp, state.rough, state.e_star, speed)
    tool_width = min(state.geom_a.dims_m[:2])
    period = 2 * (tau_asp + tool_width / C_AIR)
    release = min(0.45 * 48_000, 1 / period)
    share = (state.bump_slope**2 * (1 - state.mat_a.porosity_fibrous)
             * (1 - state.mat_b.porosity_fibrous))
    if state.smooth_patch:
        corner = min(release, state.cutoff) * math.sqrt(state.pw_share)
        corner /= math.hypot(1, state.mu)
        share = _smooth_share(state, share)
        return corner, release, share, tuple(_surface_profiles(state))
    return release, release, share, ()


def _stage_plan_assembly(state):
    """Assemble the compiled slide plan."""
    corner, release, share, profiles = _click_profile(state)
    baffle = state.flexural > 0 or state.edge_p > 0
    slider = state.slider_eff / max(state.slider_eff + state.flexural, 1.e-30)
    return CompiledSlidePlan(
        state.mu, state.strip, state.rough, math.sqrt(state.mu)*(1-state.pore),
        state.cutoff, state.p_tang, state.bank, state.struct_share,
        state.geom_b.radius_m if baffle else 0.,
        state.rolling_fraction, state.bump_slope, state.pressure_corner,
        state.p_norm, state.pw_share, corner, share, state.corr_m,
        state.r_roll, state.r_slope, state.edge_p, state.slider, slider,
        (3*state.radius/(4*state.e_star))**(1/3), min(state.geom_a.dims_m[:2]),
        state.load_eff, release,
        (3*state.corr_m**2/(4*state.e_star*state.rough))**(1/3), profiles,
        state.p_tang**2 if state.free_block else None,
    )
