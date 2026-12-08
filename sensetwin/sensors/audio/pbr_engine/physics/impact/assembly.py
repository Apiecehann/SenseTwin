"""Impact plan stages: plan assembly."""
from __future__ import annotations
import math
import numpy as np
from ...core.constants import C_AIR, PI, RHO_AIR
from ...core.shapes import SHELLS
from dataclasses import replace
from ..bank import ModalBank
from ..bodies import BodyGeometrySpec, _body_material
from ..body import compile_body_resonator
from ..contact import (
    ContactLaw,
    _contact_radius,
    _hc_b_from_restitution,
    _restitution_from_hc_b,
    compute_two_body_contact_law,
    hertz_duration,
    reduced_modulus,
)
from ..modal.plate import (
    _lid_modal_mass,
    _participating_mass,
    _plate_area_mean,
    _plate_f,
    _plate_is_clamped,
    _plate_phi,
    _plate_scale,
    _sealed_lid_modes,
    _wood_axes,
)
from ..modal.shell import _shear_patch

from ...core.flow import StageFinished

from .fields import CompiledContact, CompiledImpactPlan
from .fields import (
    ImpactEvent,
    _surface_compliance,
    _volume_radiators,
    _displaced_volume_per_kg,
    _dipole_cross_integral,
)

def _stage_plan_assembly(state):
    """Assemble the compiled impact plan."""
    radius = _contact_radius(state.geom_a, state.geom_b) if state.pair_contact_radius_m is None else state.pair_contact_radius_m
    hardness = min(state.mat_a.indentation_hardness_pa, state.mat_b.indentation_hardness_pa)
    for state.i, state.ev in enumerate(state.events):
        m = state.reduced_mass
        v = state.ev.v_impact_m_s
        if state.ev.energy_j is not None:
            # Normal work includes the work of a drive between sampled frames.
            # Keep the reduced mass for an undersampled approach. At higher
            # measured speeds only a fraction of that mass participates.
            state.work_speed = math.sqrt(2*state.ev.energy_j/m)
            if v < state.work_speed:
                v = state.work_speed
            else:
                m = 2*state.ev.energy_j/v**2
        point_a = state.points_a[state.i]
        kd = state.contact_kd if state.ev.contact_kd is None else state.ev.contact_kd
        dynamic = (state.mat_a, state.mat_b)
        law = compute_two_body_contact_law(*dynamic, state.geom_a, state.geom_b, v, m, kd, pair_contact_radius_m=radius)
        if state.resolved and "porous_mat" not in (state.geom_a.shape,state.geom_b.shape):
            # A constant-loss viscoelastic solid has E'(f) proportional to
            # f^alpha, tan(pi*alpha/2)=eta. Treat the elastomer indentation
            # prior as a low-rate (1 Hz) modulus; keep radiating-body moduli.
            if any(mat.category=="elastomer" for mat in dynamic):
                for _ in range(3):
                    hz = max(1., .5/law.tau_c_s)
                    dynamic = tuple(replace(mat,contact_modulus_pa=mat.contact_modulus_pa*
                        hz**(2*math.atan(mat.loss_factor_eta)/PI)) if mat.category=="elastomer" else mat
                        for mat in (state.mat_a,state.mat_b))
                    law = compute_two_body_contact_law(*dynamic,state.geom_a,state.geom_b,v,m,kd,pair_contact_radius_m=radius)
        if state.resolved and state.geom_a.shape == "solid_cylinder" and state.geom_b.shape == "flat_plate":
            # An axial flat-ended punch progressively seats on the face.
            # Roughness restricts the engaged fraction of the punch radius.
            # Match its linear indentation work with the native Hertz law
            # at maximum compression, preserving measured event work.
            def punch_law(mass, speed):
                hertz = compute_two_body_contact_law(*dynamic,state.geom_a,state.geom_b,speed,mass,kd,
                                                     pair_contact_radius_m=radius)
                indentation = (1.25*mass*speed**2/hertz.k_hertz)**.4
                face = state.geom_a.dims_m[0]*indentation/(indentation+state.roughness)
                punch_k = 2*hertz.e_star_pa*face
                punch_travel = speed*math.sqrt(mass/punch_k)
                equivalent = max(hertz.k_hertz,1.25*mass*speed**2/punch_travel**2.5)
                return hertz._replace(k_hertz=equivalent,tau_c_s=hertz.tau_c_s*(hertz.k_hertz/equivalent)**.4)

            law = punch_law(m,v)
            if state.geom_b.support_boundary == "rail_supported" and not state.geom_b.is_static:
                # The slab does not recoil as a rigid lump. Match the final
                # kinetic energy of its driven modes to J^2/(2*M_drive).
                # A finite half-sine pulse weights each mobility by |F(f)/J|^2.
                state.bank = state.banks[1]
                mobility = state.bank.per_event_pickup_gains[state.i]**2/state.bank.mass_kg
                # The incoming approach speed is fixed before collision.
                # Only the relative degree of freedom accepts rebound work.
                incident_mass = m
                for _ in range(8):
                    ft = state.bank.frequency_hz*law.tau_c_s
                    spectrum = PI/4*(np.sinc(ft+.5)+np.sinc(ft-.5))
                    inv = (0. if state.geom_a.is_static else 1/state.ma) + mobility @ spectrum**2
                    if inv <= 0.:
                        break
                    m = min(incident_mass,1/inv)
                    if state.ev.measured_load and state.ev.energy_j is not None and state.ev.measured_load[0] > 0:
                        # An actuator can continue to do normal work during
                        # loading. The elastic pulse is bounded by both the
                        # recorded work and the integrated normal reaction.
                        impulse = state.ev.measured_load[0]
                        v = min(math.sqrt(2*state.ev.energy_j/m),impulse/(2*m))
                    law = punch_law(m,v)
        compliance = 0.
        if not (state.geom_a.shape in SHELLS and state.geom_b.shape in SHELLS):
            compliance = (_surface_compliance(state.mat_a, state.geom_a, point_a, law.tau_c_s, state.resolved)
                          + _surface_compliance(state.mat_b, state.geom_b, state.ev.point_b, law.tau_c_s, state.resolved))
        if state.geom_a.shape in SHELLS and state.geom_b.shape in SHELLS:
            # Beyond one wall gauge of local indentation the shell flexes in series.
            force = law.k_hertz**.4*(1.25*m*v*v)**.6
            for shell, stock in ((state.geom_a, state.mat_a), (state.geom_b, state.mat_b)):
                r, _, gauge = shell.dims_m
                bending_k = 8*stock.youngs_pa*gauge**2/(r*math.sqrt(12*(1-stock.poisson**2)))
                # Average the yielded annular area over the growing indentation.
                yield_fraction = max(0., 1-(bending_k*gauge/force)**2)
                compliance += yield_fraction/bending_k
        if compliance:
            law = compute_two_body_contact_law(*dynamic, state.geom_a, state.geom_b, v, m, kd, compliance, pair_contact_radius_m=radius)
        # Hertz trial pressure compared with mean indentation hardness at
        # gross plastic flow. Above onset the rebounding elastic contact
        # carries a smaller fraction of the work into coherent vibration.
        indentation = (1.25*m*v*v/law.k_hertz)**.4
        peak_force = law.k_hertz*indentation**1.5
        patch = (3*peak_force*radius/(4*law.e_star_pa))**(1/3)
        mean_pressure = peak_force/(PI*patch**2)
        if mean_pressure > hardness:
            # A fully plastic impression supports F = H*pi*R*delta.
            # Its additional local travel is in series with any panel flex.
            extra_travel = patch**2/radius*(mean_pressure/hardness-1.)
            law = compute_two_body_contact_law(*dynamic, state.geom_a, state.geom_b, v, m, kd,
                                               compliance + extra_travel/peak_force, pair_contact_radius_m=radius)
            recoil = (hardness/mean_pressure)**.625
            restitution = _restitution_from_hc_b(law.diss_hc * v)
            law = law._replace(diss_hc=_hc_b_from_restitution(restitution * recoil) / v)
            for state.bank in state.banks:
                state.bank.per_event_pickup_gains[state.i] *= recoil
            # Derive post-plastic force and plastic contact footprint from final constitutive state.
            indentation = (1.25*m*v*v/law.k_hertz)**.4
            peak_force = law.k_hertz*indentation**1.5
            patch = math.sqrt(peak_force/(PI*hardness))
        cutoff = min(.8/law.tau_c_s, 8500.)
        # Signed compact accelerating-body dipole at 1 m with equal-and-opposite
        # forces (+F on A, -F on B) and center-to-center propagation phase delay.
        # A shell reduces only its own displaced-volume contribution.
        if state.rail_punch:
            direct = RHO_AIR/(2*C_AIR)*3*state.u_a/(4*PI*math.sqrt(3))
        else:
            sep_m = (abs(state.dipole_radii[1] - state.dipole_radii[0])
                     if state.geom_a.support_boundary == "nested_in_vessel"
                     else (state.dipole_radii[0] + state.dipole_radii[1]))
            alpha_dip = PI * sep_m / max(C_AIR * law.tau_c_s, 1.0e-12)
            mean_sq_dip = max(0.0, (state.u_a*state.u_a + state.u_b*state.u_b)/3.0 - 2.0*state.u_a*state.u_b*_dipole_cross_integral(alpha_dip))
            direct = (RHO_AIR/(2*C_AIR) * 3/(4*PI)) * (1-state.pore)**2 * math.sqrt(mean_sq_dip)
        rolling_pair = state.geom_a.support_boundary == state.geom_b.support_boundary == "table_resting"
        if state.geom_a.shape == state.geom_b.shape == "solid_sphere" and (state.support_table or rolling_pair):
            aperture = state.support_table.radius_m if state.support_table else math.sqrt(2*C_AIR*state.geom_a.radius_m/cutoff)
            ka = 2*PI*cutoff*aperture/C_AIR
            direct *= 1+ka**2/(1+ka**2)
        rough_fraction = min(1., state.roughness/radius)
        texture = (direct/law.tau_c_s * math.sqrt(rough_fraction)*(1-state.pore)
                   / (1+(state.transit/law.tau_c_s)**2))
        skin = 0.
        # Dynamic surface compliances matching law.e_star_pa identically so C_i/(C_a+C_b) in [0, 1].
        c_pair = [
            (1.0 - dm.poisson**2) / (dm.contact_modulus_perp_pa if gg.face_indentation else dm.contact_modulus_pa)
            for dm, gg in zip(dynamic, (state.geom_a, state.geom_b))
        ]
        c_total = c_pair[0] + c_pair[1]
        radiators = []
        fronts = []
        for idx_b, (state.mat, g, other, local_mass, state.bank) in enumerate((
            (state.mat_a, state.geom_a, state.geom_b, state.ma, state.banks[0]), (state.mat_b, state.geom_b, state.geom_a, state.mb, state.banks[1])
        )):
            # In a thin bonded layer the backing carries part of the force.
            # Footprint follows indentation geometry, not half-space force alone.
            acoustic_patch = min(patch, math.sqrt(radius*indentation)) if g.is_static and g.shape == "porous_mat" else patch
            other_mat = state.mat_b if state.mat is state.mat_a else state.mat_a
            radiators.extend(_volume_radiators(state.mat, g, other, local_mass, state.bank, state.i, acoustic_patch, other_mat=other_mat))
            if state.resolved and g.shape in {"flat_plate","closed_hollow_box","thin_bowl_shell"} and other.shape not in SHELLS:
                # Early outgoing bending wave. The first J0 lobe sweeps
                # 2*pi*j01*J1(j01)/k_b^2 of surface, k_b^2 = omega/beta.
                # Rayleigh pressure rho_air*dU/dt/(2*pi*r), divided by the
                # point impedance 8*rho*h*beta, gives Pa/N at one metre.
                h = g.wall_thickness_m or g.dims_m[2]
                beta = _plate_scale(state.mat,h)
                span = 2*g.radius_m if g.shape in SHELLS else min(g.dims_m[:2])
                if h < span/4:
                    areal_mass = state.mat.density_kg_m3*h
                    if g.support_boundary == "rail_supported":
                        areal_mass = g.mass_kg/g.area_m2
                        axes,shear = _wood_axes(state.mat)
                        et = axes[2]
                        ex = g.flexural_modulus_pa or state.mat.youngs_pa
                        d11 = ex*h**3/(12*(1-state.mat.poisson**2*et))
                        theta = (np.arange(32)+.5)*PI/64
                        cx,sy = np.cos(theta)**2,np.sin(theta)**2
                        cross = state.mat.poisson*et+2*shear[2]*(1-state.mat.poisson**2*et)
                        rigidity = d11*(cx**2+2*cross*cx*sy+et*sy**2)
                        beta = 1/np.mean(np.sqrt(areal_mass/rigidity))
                    impedance = 8*areal_mass*beta
                    transmission = impedance/(impedance + peak_force/v)
                    pressure = 1.24846*RHO_AIR*transmission/(8*areal_mass)
                    if g.shape in SHELLS:
                        r, depth, _ = g.dims_m
                        pressure *= math.sin(2*math.atan(depth/r))
                    elif g.shape == "flat_plate" and g.is_static:
                        pressure *= min(1., 2*PI*h/(C_AIR*law.tau_c_s))
                    elif g.shape == "flat_plate":
                        pressure /= math.sqrt(3)  # angle-averaged free-panel dipole
                    low = beta*(PI/span)**2/(2*PI)
                    footprint = max(patch,h)
                    high = min(beta/(2*PI*footprint**2), C_AIR/(2*footprint))
                    if g.support_boundary == "rail_supported":
                        cs = math.sqrt(5/6*ex*math.sqrt(shear[0]*shear[1])*h/areal_mass)
                        high = min(beta/(2*PI*patch**2*math.hypot(1.,beta/(cs*patch))),
                                   C_AIR/(2*patch))
                    if g.shape == "flat_plate":
                        aperture = span
                        if g.support_boundary == "rail_supported":
                            aperture = min(span,2*math.sqrt(beta*law.tau_c_s))
                        high = min(high,C_AIR/aperture)
                    if high > low:
                        fronts.append((pressure,low,high))
            if g.shape == "solid_sphere" and state.mat.category == "elastomer":
                skin_patch = min(g.radius_m, patch)
                compliance_share = c_pair[idx_b] / c_total if c_total > 0.0 else 0.5
                skin += RHO_AIR*g.radius_m*skin_patch*compliance_share/(2*g.mass_kg)
        puff = math.hypot(*(port.puff_pa_per_n for port in radiators))
        engaged_radius = 0.
        if state.rail_punch:
            work = .5*m*v*v
            state.ev_kin[state.i] = (m, v, work, m*v)
            hertz_k = 4/3*law.e_star_pa*math.sqrt(radius)
            ind_eng = (1.25*m*v*v/hertz_k)**.4
            engaged_radius = state.geom_a.dims_m[0]*ind_eng/(ind_eng+state.roughness)
        state.contacts.append(CompiledContact(state.ev.time_s, v, m, law, cutoff, direct, texture, puff,
                                        tuple(radiators), skin, tuple(fronts), state.ev.measured_load, state.ev.load_intervals, engaged_radius,
                                        state.banks[1].per_event_pickup_gains[state.i] if state.rail_punch else None))
    if state.events and state.rail_punch:
        state.bound_pickups()
    box_work = tuple(kin[2] for kin in state.ev_kin) if "closed_hollow_box" in (state.geom_a.shape, state.geom_b.shape) else ()
    return CompiledImpactPlan(*state.banks, tuple(state.contacts), state.transit, state.resolved,
                              state.geom_a.mass_kg if state.rail_punch else 0., box_work)
