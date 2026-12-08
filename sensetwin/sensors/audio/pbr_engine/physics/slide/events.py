"""Slide plan stages: shares and assembly."""
from __future__ import annotations
import math
import numpy as np
from ...core.constants import AIR_IMPEDANCE, C_AIR, PI
from dataclasses import replace
from ..bank import ModalBank
from ..bodies import BodyGeometrySpec, _body_material
from ..body import compile_body_resonator
from ..contact import _contact_radius, hertz_duration, reduced_modulus
from ..modal.plate import _plate_scale, _table_modes, plate_work_fraction

from ...core.flow import StageFinished

from .fields import (
    CompiledSlidePlan,
    _slide_plate_efficiency,
    panel_radiation,
    _panel_radiation_efficiency,
)

def _stage_profile_shares(state):
    """Resolve profile corners and structural shares."""
    state.struct_share = (state.flexural+state.slider_eff) / state.transmission if state.transmission > 0.0 else 0.0
    state.edge_p = 0.0
    if state.edge_contact and len(state.bank.frequency_hz) > 0:
        h_rec = state.geom_b.wall_thickness_m or min(state.geom_b.dims_m)
        eff_edge = _panel_radiation_efficiency(state.mat_b, (state.geom_b.dims_m[0], state.geom_b.dims_m[1], h_rec), state.geom_b.mass_kg, state.cutoff)
        angle = state.bump_slope if state.rolling else min(1.0, max(state.geom_a.dims_m) / max(state.geom_b.dims_m[:2])) / math.sqrt(6.0)
        state.edge_p = math.sqrt(AIR_IMPEDANCE * eff_edge / (2.0 * PI)) * angle
        p_tang_new = math.hypot(state.p_tang, state.edge_p)
        if p_tang_new > 0.0:
            state.struct_share = (state.struct_share * state.p_tang**2 + state.edge_p**2) / (p_tang_new**2)
        state.p_tang = p_tang_new
        state.p_norm = math.hypot(state.p_norm, state.edge_p*math.sqrt(state.normal_transfer)) if state.rolling else 0.0
    if (state.rolling and state.is_flat_receiver and state.geom_b.support_boundary == "table_resting"
            and not state.geom_b.is_static and "plate" in state.bank.labels):
        # Normal rolling work already enters the panel mechanically. The ball
        # and panel mobilities divide that work before internal and air losses
        # compete. The thin wall's bending impedance scales as gauge squared.
        state.h = state.geom_b.wall_thickness_m or state.geom_b.dims_m[2]
        z_panel = 8*state.mat_b.density_kg_m3*state.h*_plate_scale(state.mat_b, state.h)
        state.omega = 2*PI*state.cutoff
        inertance = state.geom_a.mass_kg*state.omega
        coupled = inertance**2/(math.hypot(inertance, z_panel, state.omega*state.fixture_mass_kg)**2)
        efficiency = panel_radiation(state.mat_b, state.geom_b.dims_m, state.geom_b.mass_kg, state.cutoff)
        extra = (1-state.flexural)*coupled*efficiency/2  # two panel faces
        state.p_norm = math.hypot(state.p_norm, state.radiating_fraction*math.sqrt(AIR_IMPEDANCE*extra*state.normal_transfer/(2*PI)))
    elif state.rolling and state.geom_b.shape == "thin_bowl_shell" and len(state.bank.frequency_hz):
        # Energy placed in the fundamental wall motion radiates through the
        # bowl aperture. Use the participating wall mass, not the mass of a
        # block filling the bowl. The contact patch limits the incident band.
        i = np.argmin(state.bank.frequency_hz)
        m_wall = state.bank.mass_kg[i]
        matched = 4*state.geom_a.mass_kg*m_wall/(state.geom_a.mass_kg+m_wall)**2
        bandwidth = state.cutoff**2/(state.cutoff**2+state.bank.frequency_hz[i]**2)
        air_loss = state.air[i]/(state.air[i]+state.omega[i]*m_wall*state.mat_b.loss_factor_eta)
        # A moving normal reaction also bends the curved wall as its line of
        # action rotates. This work need not overcome the ball's hysteretic
        # rolling moment a second time to radiate through the aperture.
        # On a spherical cap, area is uniform in cos(theta). The mean
        # squared transverse component of the unit normal is <sin²(theta)>.
        sag = state.geom_b.dims_m[1]/state.cap_radius
        turning = sag*(1-sag/3)
        normal_eff = state.flexural*state.normal_transfer + (1-state.flexural)*matched*bandwidth*air_loss*state.recoverable*turning
        state.p_norm = state.radiating_fraction*math.sqrt(AIR_IMPEDANCE*normal_eff/(2*PI))
    cutting = state.smooth_patch and (state.mat_a.category == "stone" or
                                (state.mat_a.category == "metal" and state.geom_a.shape == "flat_plate"
                                 and state.geom_a.contact_radius_m))
    if cutting:
        # Roughness redirects traction through the local slope. Independent
        # cutting junctions scatter this share into broadband board motion.
        state.struct_share *= state.mu**2 / max(state.mu**2 + state.bump_slope**2, 1.e-30)
        # A loaded junction sees the opposite body's point impedance through
        # the Hertz spring. Its real part damps both driven modal banks.
        def loaded_modes(modes, other, geometry, port_dashpot=0.):
            h = geometry.wall_thickness_m or min(geometry.dims_m)
            resistance = 8*other.density_kg_m3*h*_plate_scale(other, h)
            omega = 2*PI*modes.frequency_hz
            damping = resistance / (1+(omega*resistance/(2*state.e_star*state.patch))**2)
            if port_dashpot and len(omega):
                damping += port_dashpot*modes.per_event_pickup_gains[0]**2
            eta = modes.loss_eta + damping/(modes.mass_kg*omega)
            return replace(modes, loss_eta=eta, rt60_s=2*math.log(1000)/(omega*eta))
        state.bank = loaded_modes(state.bank, state.stock, state.slider_shape)
        # The normal dashpot also sees motion of the tool at this port. A
        # lumped contact-compliance mode already contains its solver damping.
        slider_kd = 0. if "contact_compliance" in state.slider.labels else state.contact_kd
        state.slider = loaded_modes(state.slider, state.mat_b, state.geom_b, slider_kd)
    h_receiver = state.geom_b.wall_thickness_m or state.geom_b.dims_m[2]
    dashpot = state.contact_kd or 0.
    if state.rolling:
        # The solver dashpot acts on normal approach. A rolling centre climbs
        # a summit of height h over a chord ~sqrt(2*R*h), so its squared
        # normal velocity is bounded by 2*h/R times the travel speed squared.
        dashpot *= min(state.bump_slope**2, 2*state.rough/state.r_roll)
    state.pw_share = plate_work_fraction(state.mat_b, h_receiver, dashpot) if dashpot > 0. else 1.0
    state.spacing = state.rough / max(state.bump_slope, np.finfo(float).eps)
    state.corr_m = (float(np.clip(math.sqrt(state.rough * state.spacing), 50.0e-6, 300.0e-6)) / math.hypot(1.0, state.mu)
              if (state.smooth_patch and state.pore < 0.5) else state.spacing * (1.0 - state.pore))


def _stage_plan_assembly(state):
    """Assemble the compiled slide plan."""
    m_asp = (4.0 * PI / 3.0) * state.mat_a.density_kg_m3 * (state.rough ** 3)
    tau_asp = hertz_duration(m_asp, state.rough, state.e_star, math.sqrt(2.0 * 9.81 * state.rough))
    tool_width = min(state.geom_a.dims_m[:2])
    click_corner = min(0.45 * 48_000.0, 1.0 / (2.0 * (tau_asp + tool_width / C_AIR)))
    release_corner = click_corner
    if state.smooth_patch:
        click_corner = min(click_corner, state.cutoff) * math.sqrt(state.pw_share) / math.hypot(1.0, state.mu)
    click_share = (state.bump_slope ** 2) * (1.0 - state.mat_a.porosity_fibrous) * (1.0 - state.mat_b.porosity_fibrous)
    surface_profiles = []
    if state.smooth_patch:
        # Treat interlocking slopes on the two faces as independent. The
        # friction angle bounds each slope, and pores reduce its solid area.
        for face in (state.mat_a, state.mat_b):
            state.slope = math.sqrt(max(face.mu_static**2-face.mu_dynamic**2, 0.))*(1-face.porosity_fibrous)
            if state.slope > 0:
                surface_profiles.append((face.scrape_strip, state.slope, face.surface_roughness_m/state.slope))
        state.strip = (state.mat_a if state.mat_a.surface_roughness_m > state.mat_b.surface_roughness_m else state.mat_b).scrape_strip
        if state.mat_a.category == "stone":
            state.strip = state.mat_a.scrape_strip
        # RMS summit spacing and parallel contact paths are separate lengths.
        state.corr_m = math.hypot(state.rough, math.sqrt(state.rough*state.spacing)*(1-state.pore))
        # Elastic unloading competes with bending. Asperities submerged by
        # the mean indentation no longer produce distinct compression pulses.
        indentation = state.patch**2/state.radius
        burst = click_share*state.rough/math.hypot(state.rough, indentation, state.patch)
        click_share = state.struct_share*burst/(1+burst)
    return CompiledSlidePlan(
        state.mu, state.strip, state.rough, math.sqrt(state.mu)*(1-state.pore), state.cutoff,
        state.p_tang, state.bank, state.struct_share,
        state.geom_b.radius_m if (state.flexural > 0.0 or state.edge_p > 0.0) else 0.,
        state.rolling_fraction, state.bump_slope, state.pressure_corner, state.p_norm,
        state.pw_share, click_corner, click_share, state.corr_m, state.r_roll, state.r_slope, state.edge_p,
        state.slider, state.slider_eff/max(state.slider_eff+state.flexural, 1.e-30),
        (3*state.radius/(4*state.e_star))**(1/3), min(state.geom_a.dims_m[:2]), state.load_eff, release_corner,
        (3*state.corr_m**2/(4*state.e_star*state.rough))**(1/3), tuple(surface_profiles),
        state.p_tang**2 if state.free_block else None,
    )
