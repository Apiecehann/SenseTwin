"""Slide plan stages: contact fields and mode banks."""
from __future__ import annotations
import math
import numpy as np
from ...core.constants import AIR_IMPEDANCE, AUDIO_BAND_HZ, C_AIR, PI, RHO_AIR
from dataclasses import replace
from ..bank import ModalBank
from ..bodies import BodyGeometrySpec, _body_material
from ..body import compile_body_resonator
from ..contact import _contact_radius, hertz_duration, reduced_modulus
from ..modal.plate import _plate_scale, _table_modes, plate_work_fraction

from .fields import (
    CompiledSlidePlan,
    _slide_plate_efficiency,
    panel_radiation,
    _panel_radiation_efficiency,
)

def _stage_contact_fields(state):
    """Resolve contact, pore and patch fields."""
    if state.contact_kd is not None and (not math.isfinite(state.contact_kd) or state.contact_kd < 0.0):
        raise ValueError("Invalid slide contact dashpot")
    if state.preload_n is not None and (not math.isfinite(state.preload_n) or state.preload_n < 0.0):
        raise ValueError("Invalid slide preload")
    state.rough = math.hypot(state.mat_a.surface_roughness_m, state.mat_b.surface_roughness_m)
    state.mu = math.sqrt(state.mat_a.mu_dynamic*state.mat_b.mu_dynamic) if state.contact_mu is None else max(0., float(state.contact_mu))
    state.e_star = reduced_modulus(state.mat_a, state.mat_b)
    state.impedance = math.sqrt(state.e_star*math.sqrt(state.mat_a.density_kg_m3*state.mat_b.density_kg_m3))
    state.local = 4*AIR_IMPEDANCE*state.impedance/(AIR_IMPEDANCE+state.impedance)**2
    state.pore = max(state.mat_a.porosity_fibrous, state.mat_b.porosity_fibrous)
    state.length = max(state.geom_b.dims_m[:2])
    state.load_eff = state.preload_n if (state.preload_n is not None and state.preload_n > 0.0) else state.geom_a.mass_kg * 9.81
    state.radius = _contact_radius(state.geom_a, state.geom_b)
    state.patch = min((3*state.load_eff*state.radius/(4*state.e_star))**(1/3),
                state.geom_a.radius_m, state.geom_b.radius_m)
    state.speed_scale = math.sqrt(9.81*(math.sqrt(state.geom_a.radius_m*state.length) if state.rolling else state.length))
    spatial_scale = 2*state.patch
    state.is_flat_receiver = state.geom_b.shape in {"flat_table", "flat_plate"}
    state.cutoff = min(8500., state.speed_scale/(2*PI*math.hypot(state.rough, spatial_scale)))
    state.rolling_fraction = 1/3 if state.rolling else 1.
    state.bump_slope = state.rough/math.hypot(state.patch, state.rough)
    state.strip = state.mat_b.scrape_strip or state.mat_a.scrape_strip
    state.corner_ratio = 0.5 if state.rolling else 0.0


def _stage_mode_banks(state):
    """Build the slide mode banks and profiles."""
    if state.guided:
        # A guided tool also drives the receiver normal to the mean surface.
        # The contact renews across a summit rather than a full block footprint.
        if state.pore > .5:
            texture_mat = state.mat_a if state.mat_a.porosity_fibrous >= state.mat_b.porosity_fibrous else state.mat_b
            state.strip = texture_mat.scrape_strip
            frame_compliance = 3*(1-2*texture_mat.poisson)/texture_mat.youngs_pa
            pore_bulk = 1/(state.pore/(RHO_AIR*C_AIR**2)+(1-state.pore)*frame_compliance)
            pore_speed = math.sqrt(pore_bulk/texture_mat.density_kg_m3)
            width = 2*math.sqrt(texture_mat.surface_roughness_m*state.patch)
            state.cutoff = min(8500., pore_speed/(2*PI*width))
            state.corner_ratio = 0.5
        elif state.geom_a.contact_radius_m is not None:
            if state.mat_a.category == "stone":
                state.strip = state.mat_a.scrape_strip
            state.cutoff = min(8500., state.speed_scale/(2*PI*math.hypot(state.patch, state.rough/2)))
            if state.mat_a.category == "metal":
                width = max(state.geom_a.dims_m) if state.geom_a.shape == "flat_table" else sorted(state.geom_a.dims_m)[1]
                state.cutoff = min(state.cutoff, C_AIR/(2*width))
            state.corner_ratio = 0.5
        else:
            state.cutoff = min(8500., state.speed_scale/(2*PI*math.hypot(state.rough, state.patch/2)))
            state.corner_ratio = state.bump_slope / 2.0
    if state.smooth_patch and state.contact_kd and state.contact_kd > 0.0:
        r_kd = state.geom_a.contact_radius_m or min(state.geom_a.dims_m) / 2.0
        k_t = (6.0 * (state.e_star ** 2) * r_kd * state.load_eff) ** (1.0 / 3.0)
        f_d = k_t / (2.0 * PI * state.contact_kd)
        if f_d > 0.0:
            state.cutoff = 1.0 / math.hypot(1.0 / state.cutoff, 1.0 / f_d)
    state.pressure_corner = state.cutoff * state.corner_ratio
    load = (state.geom_a, state.mat_a) if state.geom_b.is_static and state.mat_b.category == "elastomer" else None
    state.bank = compile_body_resonator(state.mat_b, state.geom_b, state.support_table, contact_load=load)
    state.flexural = 0.
    if state.is_flat_receiver and ("plate" in state.bank.labels or (state.rolling and "pad_shear" in state.bank.labels)):
        state.flexural = (1-state.local)*_slide_plate_efficiency(state.mat_b, state.geom_b, state.cutoff)
    if state.rolling and state.geom_b.shape == "thin_bowl_shell" and len(state.bank.frequency_hz):
        # Normal point mobility of the curved wall. Bending resistance is
        # in quadrature with membrane stiffness from the shell curvature.
        state.h = state.geom_b.wall_thickness_m or state.geom_b.dims_m[2]
        state.omega = 2*PI*state.bank.frequency_hz
        state.cap_radius = (state.geom_b.dims_m[0]**2 + state.geom_b.dims_m[1]**2)/(2*state.geom_b.dims_m[1])
        stiffness = state.mat_b.youngs_pa*state.h*(state.h/state.cap_radius)
        state.impedance = np.hypot(8*state.mat_b.density_kg_m3*state.h*_plate_scale(state.mat_b, state.h), stiffness/state.omega)
        state.area = state.geom_b.area_m2/4
        state.ka = state.omega*math.sqrt(state.area/PI)/C_AIR
        state.air = AIR_IMPEDANCE*state.area*state.ka**2/(1+state.ka**2)
        state.transmission = 4*state.air*state.impedance/(state.air+state.impedance)**2
        weights = state.bank.gain_rad**2/(1+(state.bank.frequency_hz/state.cutoff)**4)
        state.flexural = (1-state.local)*float(np.dot(weights, state.transmission))/max(float(weights.sum()), 1.e-30)
    state.slider = None
    state.slider_eff = 0.
    if state.smooth_patch:
        # Equal traction acts at both ports. Average modal mobility is
        # proportional to inverse point impedance. Air loading consumes a
        # fraction of the available work at each port.
        state.slider_shape = state.geom_a
        if state.geom_a.shape == "solid_block" and min(state.geom_a.dims_m) < max(state.geom_a.dims_m)/4:
            state.slider_shape = replace(state.geom_a, shape="flat_plate", dims_m=tuple(sorted(state.geom_a.dims_m, reverse=True)))
        state.bank = replace(state.bank, gain_rad=state.bank.gain_rad*abs(state.bank.per_event_pickup_gains[0]))
        state.stock = state.slider_material or state.mat_a
        state.slider_shape = replace(state.slider_shape, material=state.stock.name, material_prior=state.stock)
        state.slider = compile_body_resonator(state.stock, state.slider_shape)
        if not len(state.slider.frequency_hz):
            # Short stiff stock can have no audible free modes. Its inertia
            # still rocks on the tangent stiffness of the loaded summits.
            stiffness = 2*state.e_star*state.patch
            state.omega = math.sqrt(stiffness/state.geom_a.mass_kg)
            hz = state.omega/(2*PI)
            eta = state.stock.loss_factor_eta + (state.contact_kd or 0.)/(state.geom_a.mass_kg*state.omega)
            if 0 < hz < AUDIO_BAND_HZ and 0 < eta < 2:
                state.slider = ModalBank(np.array([hz]), np.array([math.log(1000)/(PI*hz*eta)]),
                    np.array([state.geom_a.mass_kg]), np.array([RHO_AIR*state.geom_a.area_m2*hz]),
                    np.ones((1, 1)), ("contact_compliance",), np.array([eta]))
        def conductance(mat, geom, modes):
            if not len(modes.frequency_hz):
                return 0.
            h = geom.wall_thickness_m or min(geom.dims_m)
            impedance = 8*mat.density_kg_m3*h*_plate_scale(mat, h)
            return AIR_IMPEDANCE*geom.area_m2/impedance
        ga = conductance(state.stock, state.slider_shape, state.slider)
        gb = conductance(state.mat_b, state.geom_b, state.bank)
        state.slider_eff = ga/(1+ga+gb)
        state.flexural = min(1-state.local, max(state.flexural, gb/(1+ga+gb)))
        state.slider_eff = min(state.slider_eff, 1-state.local-state.flexural)
    elif state.guided and state.geom_a.contact_radius_m and state.mat_a.category == "metal":
        blade = replace(state.geom_a, shape="flat_table")
        blade_bank = compile_body_resonator(state.mat_a, blade)
        blade_eff = (1-state.local-state.flexural)*_slide_plate_efficiency(state.mat_a, blade, state.cutoff)
        if len(blade_bank.frequency_hz) and blade_eff > 0.:
            def face_gains(face, efficiency):
                return math.sqrt(efficiency)*face.gain_rad/max(face.gain_rad.sum(), 1.e-15)
            state.bank = ModalBank(np.r_[state.bank.frequency_hz, blade_bank.frequency_hz],
                             np.r_[state.bank.rt60_s, blade_bank.rt60_s], np.r_[state.bank.mass_kg, blade_bank.mass_kg],
                             np.r_[face_gains(state.bank, state.flexural), face_gains(blade_bank, blade_eff)],
                             np.column_stack((state.bank.per_event_pickup_gains, blade_bank.per_event_pickup_gains)),
                             state.bank.labels+blade_bank.labels, np.r_[state.bank.loss_eta, blade_bank.loss_eta])
            state.flexural += blade_eff
    state.free_block = not state.guided and not state.rolling and state.geom_a.shape == "solid_block" and state.geom_b.shape == "flat_table"
    if state.free_block and state.bank.plate_wavenumbers is not None:
        # Top-face traction applies a bending moment F*h/2. Average the
        # unresolved heading in power, then integrate over the loaded face.
        plate = np.asarray(state.bank.labels) == "plate"
        kx, ky = state.bank.plate_wavenumbers[plate].T
        l, w = state.geom_a.dims_m[:2]
        state.h = state.geom_b.wall_thickness_m or state.geom_b.dims_m[2]
        state.slope = state.rough*math.sqrt(2/(l*w))
        footprint = np.abs(np.sinc(kx*l/(2*PI))*np.sinc(ky*w/(2*PI)))
        projection = np.minimum(1., footprint*np.hypot(state.slope, state.h*np.hypot(kx, ky)/math.sqrt(8)))
        weights = state.bank.gain_rad[plate]**2/(1+(state.bank.frequency_hz[plate]/state.cutoff)**8)
        state.flexural *= float(weights @ projection**2/weights.sum()) if weights.any() else 0.
        gains = state.bank.gain_rad.copy()
        gains[plate] *= projection
        state.bank = replace(state.bank, gain_rad=gains)
    state.transmission = state.local+state.flexural+state.slider_eff
    ratio = math.sqrt(state.mat_a.mu_dynamic*state.mat_b.mu_dynamic/(state.mat_a.mu_static*state.mat_b.mu_static))
    release = max(0., 1-ratio**2)
    state.elastic_share = release/(release+2*ratio) if release else 0.
    state.elastic_share *= math.exp(-PI*max(state.mat_a.loss_factor_eta, state.mat_b.loss_factor_eta))
    if state.rolling:
        state.elastic_share *= state.rolling_fraction
    elif state.guided:
        normal_share = state.bump_slope**2
        state.elastic_share += (1-state.elastic_share)*normal_share
    state.rt_bank = state.bank.rt60_s


def _stage_pressure_shares(state):
    """Resolve pressure shares and radiation split."""
    if len(state.rt_bank):
        transit = min(state.geom_a.dims_m[:2])/math.sqrt(9.81*state.length)
        # Patch transit is an amplitude correlation time. Convert to the
        # bank's 60 dB decay convention before adding independent loss rates.
        if state.smooth_patch:
            transit *= math.log(1000.)
        state.rt_bank = 1.0 / (1.0 / state.rt_bank + 1.0 / transit)
    state.radiating_fraction = 1-state.pore
    if state.guided and state.pore > .5:
        loss = max(state.mat_a.loss_factor_eta, state.mat_b.loss_factor_eta)
        if len(state.rt_bank):
            state.rt_bank = 1.0 / (1.0 / state.rt_bank + PI * state.bank.frequency_hz * state.pore * loss / math.log(1000))
        state.radiating_fraction = math.hypot(1-state.pore, state.pore*math.exp(-PI*max(state.mat_a.loss_factor_eta, state.mat_b.loss_factor_eta)))
    if state.contact_kd and state.contact_kd > 0.0 and len(state.rt_bank):
        damping = state.contact_kd
        if state.smooth_patch:
            # The solver damper measures relative normal motion at the port.
            # Refer it to modal coordinates through the local mode shapes.
            damping = damping*state.bank.per_event_pickup_gains[0]**2
        rate_kd = math.log(1000.0) / state.rt_bank + damping / (2.0 * state.bank.mass_kg)
        state.rt_bank = math.log(1000.0) / rate_kd
    eta_bank = np.log(1000.0) / (PI * state.bank.frequency_hz * state.rt_bank) if len(state.bank.frequency_hz) else state.bank.loss_eta
    state.bank = replace(state.bank, rt60_s=state.rt_bank, loss_eta=eta_bank)
    blade_edge = (state.mat_a.category == "metal" and state.geom_a.contact_radius_m is not None
                  and state.geom_a.contact_radius_m <= .005 and state.geom_a.shape != "flat_table")
    if state.guided and (blade_edge or state.mat_a.category == "porous_soft" and state.pore > .5):
        state.radiating_fraction *= math.sqrt(2*PI)
    tangential_work = state.transmission*state.elastic_share
    if not state.rolling and state.geom_a.shape == state.geom_b.shape == "solid_block":
        # On thick stock there is little panel mobility. Summit height
        # variations lift the slider against its weight. Use the Hertz
        # tangent stiffness and the exposed top's baffled piston resistance.
        state.omega = math.sqrt(2*state.e_star*state.patch/state.geom_a.mass_kg)
        state.area = state.geom_a.area_m2
        state.ka = state.omega*state.geom_a.radius_m/C_AIR
        resistance = AIR_IMPEDANCE*state.area*state.ka**2/(1+state.ka**2)
        loss = state.geom_a.mass_kg*state.omega*(state.mat_a.loss_factor_eta+state.mat_b.loss_factor_eta)
        normal_work = state.bump_slope**2 * resistance/(resistance+loss+(state.contact_kd or 0.))
        tangential_work += (1-state.elastic_share)*normal_work
    state.p_tang = math.sqrt(AIR_IMPEDANCE*tangential_work/(4*PI))*state.radiating_fraction
    state.r_roll = float(state.roll_radius_m or state.geom_a.contact_radius_m or state.geom_a.radius_m)
    summit_slope = min(state.bump_slope, state.rough/(4*state.r_roll))
    state.r_slope = math.hypot(summit_slope, max(0., state.rolling_friction_m or 0.)/state.r_roll)
    state.recoverable = math.exp(-PI*max(state.mat_a.loss_factor_eta, state.mat_b.loss_factor_eta))
    elastic_arm = state.patch*state.bump_slope
    loss_arm = max(0., state.rolling_friction_m or 0.)
    coherent = elastic_arm/max(math.hypot(elastic_arm, loss_arm), 1e-15)
    state.normal_transfer = coherent**2 * state.recoverable * state.rough/math.hypot(state.rough, state.patch**2/state.r_roll)
    state.p_norm = state.radiating_fraction*math.sqrt(AIR_IMPEDANCE*state.flexural*state.normal_transfer/(2*PI)) if state.rolling else 0.0
