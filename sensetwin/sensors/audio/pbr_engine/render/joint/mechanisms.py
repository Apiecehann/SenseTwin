"""Joint render stages: mechanism families and finalize."""
from __future__ import annotations
import math
import numpy as np
from ...core.constants import AIR_IMPEDANCE, C_AIR, RHO_AIR, SR
from ..constants import GLOBAL_MIC_GAIN, _CAPTIVE_RELAXATION_S
from ..kernels.modes import band_filter
from ...evidence.vessels import bearing_radius
from ..kernels.soft import compliant_rubbing, limit_deformation_work
from ..kernels.patches import joint_panel_pressure, patch_excitation
from scipy.signal import lfilter
from ...evidence.materials import material_name
from ...physics.slide.fields import panel_radiation
from dataclasses import replace
from ...material.si.catalog import resolve_si_material

from ...core.flow import StageFinished


def _stage_joint_families(self, state):
    """Render the joint mechanism families."""
    if state.sub == "spring_latch":
        if len(state.obs.travel_speed_48k) == state.n and state.obs.spring_face_dims_m:
            # Changing displaced volume drives a compact baffled piston.
            # The dashpot limits acceleration on its mechanical m/c time.
            area = math.prod(sorted(state.obs.spring_face_dims_m)[:2])
            state.mass = state.obs.spring_moving_mass_kg or state.obs.mass_kg
            state.stiffness = state.obs.spring_stiffness_n_m or 0.
            resistance = math.sqrt(state.mass*state.stiffness) + (state.obs.spring_damping_ns_m or 0.)
            pole = math.exp(-resistance/(state.mass*SR))
            accel = lfilter([(1-pole)*SR, -(1-pole)*SR], [1., -pole], state.obs.travel_speed_48k)
            state.y += GLOBAL_MIC_GAIN*RHO_AIR*area*accel/(2*math.pi)
        if len(state.obs.angular_speed_48k) == state.n and np.any(state.obs.angular_speed_48k):
            # Rotation gives actual tangential travel at the lid bearing.
            radius = bearing_radius(state.mechanism, state.obs.mass_kg, state.moving)
            bearing = replace(state.obs, slip_speed_48k=radius*state.obs.angular_speed_48k)
            state.y += GLOBAL_MIC_GAIN*compliant_rubbing(bearing, state.moving, state.obs.power_w_48k, SR, state.obs.seed)
    elif len(state.obs.load_n_48k)==len(state.obs.slip_speed_48k)==state.n and (state.metered_joint or np.any(state.obs.load_n_48k*state.obs.slip_speed_48k)):
        # Roughness changes the bristle preload as the bearing traverses
        # the measured geometry. SDT supplies velocity at the moving port.
        mech_default = {"hinge":"lubricated_hinge_bearing", "cork_bottle":"cork"}.get(state.sub,"copper_spring")
        if state.sub == "ratchet_pawl" and state.obs.primary_material and state.obs.primary_material != "wood_medium":
            key = state.obs.primary_material
        else:
            key = mech_default
        journal = resolve_si_material(key)
        radius = state.obs.joint_radius_m if state.obs.joint_radius_m is not None else (bearing_radius(state.mechanism,state.obs.mass_kg,journal) if state.sub=="hinge" else state.obs.char_length_m/2)
        if radius <= 0 or not math.isfinite(radius):
            raise ValueError("Invalid joint radius")
        spacing = math.sqrt(radius*journal.surface_roughness_m)
        state.width = min((state.obs.specimen_dims_m or (radius,))[:2])
        rough = patch_excitation(state.obs.slip_speed_48k,spacing,state.width,SR,state.obs.seed)
        if state.sub == "cork_bottle":
            # The net neck preload averages independent cells around
            # the seal circumference. Their forces add in variance.
            rough /= math.sqrt(max(1.,2*math.pi*state.obs.neck_radius_m/spacing))
        preload = state.obs.load_n_48k*np.maximum(0.,1+math.sqrt(spacing/radius)*rough)
        if len(state.bank.frequency_hz):
            # Cap modes passed to SDT LuGre at its native 128-mode ceiling using strongest modes.
            if len(state.bank.frequency_hz) > 128:
                idx128 = np.argsort(np.abs(state.bank.per_event_pickup_gains[0]) * state.bank.gain_rad)[::-1][:128]
                idx128 = np.sort(idx128)
                lg_f, lg_rt, lg_m, lg_g = (
                    state.bank.frequency_hz[idx128], state.bank.rt60_s[idx128],
                    state.bank.mass_kg[idx128], np.abs(state.bank.per_event_pickup_gains[0, idx128]),
                )
            else:
                lg_f, lg_rt, lg_m, lg_g = (
                    state.bank.frequency_hz, state.bank.rt60_s, state.bank.mass_kg, np.abs(state.bank.per_event_pickup_gains[0])
                )
            if state.sub == "hinge" and state.obs.specimen_dims_m:
                # LuGre uses journal displacement r*theta. Refer each
                # rotational inertia I=M*L?/3 to that coordinate as I/r?.
                # The tangential force then does exactly (F*r)*dtheta work.
                gyration = max(state.obs.specimen_dims_m)/math.sqrt(3)
                lg_m = lg_m*(gyration/radius)**2
            vel = self._call_lugre_c(freqs=lg_f, rt60s=lg_rt, masses=lg_m,
                                     gains=lg_g, mat_key=key,
                                     slip_48k=state.obs.slip_speed_48k, load_48k=preload,
                                     contact_mu=state.obs.contact_mu, seed=state.obs.seed)
            state.y += self._mount_pressure(vel,state.obs,radius)
            if state.obs.specimen_dims_m or state.obs.support_dims_m:
                # Normal work on the opposing summit slopes is radiated
                # locally even when the mounting panel scarcely moves.
                normal = state.work*(journal.surface_roughness_m/spacing)**2
                state.y += GLOBAL_MIC_GAIN*compliant_rubbing(state.obs,journal,normal,SR,state.obs.seed)
        else:
            # All elastic eigenfrequencies can lie above the audio band
            # for short stock. The moving contact still radiates locally.
            state.y += GLOBAL_MIC_GAIN*compliant_rubbing(state.obs,state.moving,state.work,SR,state.obs.seed)
    elif len(state.obs.power_w_48k)==state.n:
        state.y += GLOBAL_MIC_GAIN*compliant_rubbing(state.obs,state.moving,state.obs.power_w_48k,SR,state.obs.seed)
    if (not state.captive and state.sub != "tape_measure" and len(state.obs.slip_speed_48k) == state.n
            and (state.obs.specimen_dims_m or state.obs.support_dims_m)
            and (state.metered_joint or len(state.obs.load_n_48k)==state.n)):
        housing = resolve_si_material(material_name(state.obs.source_body_material) or state.moving.name)
        state.y += GLOBAL_MIC_GAIN*joint_panel_pressure(state.obs,housing,state.wall,state.work,SR)
    if state.metered_joint:
        # Reserve the discrete-event credit for the impact renderer.
        state.y = self._budget_pressure(state.y, GLOBAL_MIC_GAIN**2*state.work*(AIR_IMPEDANCE/(2*math.pi)))
    state.events = state.obs.events
    if state.sub == "cork_bottle":
        # Released air drives both the neck slug and the finite cavity.
        # Partition by the two acoustic compliances at the seal.
        area = math.pi*state.obs.neck_radius_m**2
        neck = state.obs.neck_length_m+1.7*state.obs.neck_radius_m
        volume = state.obs.cavity_volume_m3
        f = C_AIR/(2*math.pi)*math.sqrt(area/(neck*volume))
        ka = 2*math.pi*f*state.obs.neck_radius_m/C_AIR
        air_share = area*neck/(volume+area*neck)
        state.events = []
        clip_end = min(state.obs.duration_s, state.n / float(SR))
        for event in state.obs.events:
            if event.event_role != "cork_pop":
                state.events.append(event)
                continue
            state.events.append(replace(event,energy_j=event.energy_j*(1-air_share)))
            if not (0.0 <= event.time_s < clip_end) or event.energy_j <= 0.0:
                continue
            at = min(state.n - 1, int(round(SR*event.time_s)))
            if 0 <= at < state.n:
                t = np.arange(state.n-at)/SR
                energy = event.energy_j*air_share
                rho = RHO_AIR
                sound = C_AIR
                jet_speed = math.sqrt(2*energy/(rho*area*neck))
                radiation = ka**2/2
                viscothermal = math.sqrt(1.5e-5/(math.pi*f))/state.obs.neck_radius_m
                flow_loss = jet_speed/sound
                loss = math.pi*f*(radiation+viscothermal+flow_loss)
                pulse = np.exp(-loss*t)*np.sin(2*math.pi*f*t)
                norm = (2*math.pi*f)**2/(4*loss*(loss**2+(2*math.pi*f)**2))
                # Plane-wave energy transmission at the abrupt area change
                # between the cavity and its neck, Z_volume = rho*c/area.
                cavity_area = volume/state.obs.vessel_height_m
                ratio = area/cavity_area
                wave_share = 4*ratio/(1+ratio)**2
                ring_share = (1-wave_share)*radiation/(radiation+viscothermal+flow_loss)
                gain = GLOBAL_MIC_GAIN*state.obs.seal_pressure_scale*math.sqrt(
                    energy*AIR_IMPEDANCE/(4*math.pi))
                state.y[at:] += gain*math.sqrt(ring_share/norm)*pulse
                # The initial compression and its reflection are separated
                # by the acoustic round trip along the open neck.
                state.width = max(3,round(SR*2*neck/sound))
                front = np.sin(2*math.pi*(np.arange(state.width)+.5)/state.width)
                front *= math.sqrt(wave_share*SR)/np.linalg.norm(front)
                size = min(state.width,state.n-at)
                state.y[at:at+size] += gain*front[:size]
    spring = state.mechanism.get("spring_dims_m")
    state.mass = state.obs.mass_kg
    if state.sub == "ratchet_pawl" and state.obs.spring_moving_mass_kg:
        state.mass = state.obs.spring_moving_mass_kg
    elif spring:
        # Only the local portion of the actuator travels with the spring.
        state.mass = min(state.mass, state.moving.density_kg_m3*math.prod(spring))
    if state.sub == "mortise_lock" and state.obs.specimen_dims_m and state.events:
        # At a seated stop the opposite impulse excites the housing. The
        # reduced-mass transfer bounds the share of the released work.
        state.length,state.width,state._ = sorted(state.obs.specimen_dims_m,reverse=True)
        state.gauge = min(min(state.obs.specimen_dims_m),state.obs.mass_kg/(state.moving.density_kg_m3*state.length*state.width))
        flex = state.gauge*state.moving.wave_speed_m_s/math.sqrt(12*(1-state.moving.poisson**2))
        f = math.pi*flex*(state.length**-2+state.width**-2)/2
        f = min(f,SR/8)
        panel_mass = state.moving.density_kg_m3*state.length*state.width*state.gauge/4
        transfer = 4*state.mass*panel_mass/(state.mass+panel_mass)**2
        efficiency = panel_radiation(state.moving,(state.length,state.width,state.gauge),state.obs.mass_kg,f)
        impulse_j = np.zeros(state.n)
        clip_end = min(state.obs.duration_s, state.n / float(SR))
        for ev in state.events:
            if not (0.0 <= ev.time_s < clip_end) or ev.energy_j <= 0.0:
                continue
            at = min(state.n - 1, int(round(ev.time_s * SR)))
            impulse_j[at] += float(ev.energy_j) * transfer
        impulse = np.sqrt(SR * impulse_j)
        state.y += GLOBAL_MIC_GAIN*math.sqrt(AIR_IMPEDANCE*efficiency/(2*math.pi))*band_filter(
            impulse,(max(20.,f/2),max(80.,2*f)),SR)
        state.events = [replace(ev,energy_j=ev.energy_j*(1-transfer)) for ev in state.events]
    if state.sub == "spring_latch" and "item" in state.obs.scene_bodies:
        item = state.obs.scene_bodies["item"]
        seats = [e for e in state.events if e.event_role == "item_seat"]
        if seats:
            state.events = [e for e in state.events if e.event_role != "item_seat"]
            item_material = resolve_si_material(material_name(item.get("material")) or state.wall.name)
            state.y += self._render_modal_impacts(state.bank, seats, state.n, item["mass_kg"], item_material, state.wall)
    if state.sub in {"spring_latch", "interference_plug"} and state.obs.specimen_dims_m and state.events:
        # Each body has a finite mobility at the seat. The opposite
        # impulse transfers the reduced-mass share into the housing.
        state.mass = state.obs.spring_moving_mass_kg or state.mass
        face = state.obs.support_dims_m if state.sub == "interference_plug" else state.obs.specimen_dims_m
        housing_mass = state.obs.target_mass_kg if state.sub == "interference_plug" else state.obs.mass_kg
        housing_mass = housing_mass or state.mass
        panel_mass = housing_mass/4
        transfer = 4*state.mass*panel_mass/(state.mass+panel_mass)**2
        # A moving piston in a baffle radiates rho*A*acceleration/(2*pi*r).
        # Average the retarded wave across the face and subtract its actual
        # acoustic work before distributing the residual to flexural modes.
        residual = []
        for event in state.events:
            at = round(SR*event.time_s)
            if not (state.obs.spring_face_dims_m and 0 <= at < state.n and event.energy_j > 0):
                residual.append(event)
                continue
            sides = sorted(state.obs.spring_face_dims_m)
            area = sides[0]*sides[1]
            count = max(2, math.ceil(SR*(event.tau_c_s or 0.)))
            front = np.sin(math.pi*(np.arange(count)+.5)/count)
            transit = max(1, math.ceil(2*SR*math.sqrt(area/math.pi)/C_AIR))
            front = np.convolve(front, np.ones(transit))
            front *= SR/front.sum()
            delta_v = math.sqrt(2*event.energy_j/state.mass)
            front *= RHO_AIR*area*delta_v/(2*math.pi)
            radiated = (2*math.pi/AIR_IMPEDANCE)*np.dot(front, front)/SR
            if radiated > event.energy_j:
                front *= math.sqrt(event.energy_j/radiated)
            size = min(len(front), state.n-at)
            state.y[at:at+size] += GLOBAL_MIC_GAIN*front[:size]
            residual.append(replace(event, energy_j=max(0., event.energy_j-radiated)))
        state.events = residual
        state.y += self._seated_face(state.events, state.n, face or state.obs.specimen_dims_m, housing_mass,
                               state.wall, state.obs.spring_damping_ns_m or 0., transfer)
        if state.obs.spring_face_dims_m:
            state.y += self._seated_face(state.events, state.n, state.obs.spring_face_dims_m, state.mass, state.moving,
                                   state.obs.spring_damping_ns_m or 0., 1-transfer)
        state.events = [] if state.obs.spring_face_dims_m else [replace(e, energy_j=e.energy_j*(1-transfer)) for e in state.events]


def _stage_joint_finalize(self, state):
    """Finish the joint render."""
    impacts = self._render_modal_impacts(state.bank,state.events,state.n,state.mass,state.moving,state.wall)
    if state.sub == "ratchet_pawl" and state.obs.specimen_dims_m:
        # Hertz strain energy divides in proportion to contact compliance.
        # Only the seat-side work excites the carriage and its supports.
        pawl = resolve_si_material(state.obs.primary_material)
        pawl_compliance = (1-pawl.poisson**2)/pawl.contact_modulus_pa
        seat_compliance = (1-state.moving.poisson**2)/state.moving.contact_modulus_pa
        seat_share = seat_compliance/(seat_compliance+pawl_compliance)
        state.y = limit_deformation_work(state.y+math.sqrt(seat_share)*impacts, state.obs, SR, GLOBAL_MIC_GAIN)
    else:
        state.y += impacts
    if state.sub in {"spring_latch", "interference_plug"} and len(state.obs.power_w_48k)==state.n:
        state.y = self._budget_pressure(state.y, GLOBAL_MIC_GAIN**2*self._contact_credit(state.obs))
        raise StageFinished((state.y.astype(np.float32), {"mechanism":"joint_"+state.sub, "events_count":len(state.obs.events),
                                     "modes_hz":state.bank.frequency_hz.tolist()}))
    if state.metered_joint:
        state.y = self._budget_pressure(state.y, GLOBAL_MIC_GAIN**2*self._contact_credit(state.obs))
    raise StageFinished(((.84*np.tanh(state.y/.84)).astype(np.float32), {"mechanism":"joint_"+state.sub,
            "events_count":len(state.events),"modes_hz":state.bank.frequency_hz.tolist()}))
