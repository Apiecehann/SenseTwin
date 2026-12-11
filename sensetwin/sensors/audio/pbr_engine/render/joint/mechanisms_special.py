"""Joint render families: cork pop, stop impulse and seated faces."""
from __future__ import annotations
import math
import numpy as np
from ...core.constants import AIR_IMPEDANCE, C_AIR, RHO_AIR, SR
from ..constants import GLOBAL_MIC_GAIN
from ..kernels.modes import band_filter, project_gained_source, project_source
from ...evidence.materials import material_name
from ...physics.body import compile_body_resonator
from ...physics.bodies import BodyGeometrySpec
from ...physics.slide.fields import aperture_radiation
from dataclasses import replace
from ...material.si.catalog import resolve_si_material


def _render_cork_pop(self, state):
    """Render the released air column of a cork pop."""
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
            ring = gain*math.sqrt(ring_share/norm)*pulse
            state.y[at:] += project_source(
                ring, state.obs, "specimen", "support",
                event=event if event.position_m else None)
            # The initial compression and its reflection are separated
            # by the acoustic round trip along the open neck.
            state.width = max(3,round(SR*2*neck/sound))
            front = np.sin(2*math.pi*(np.arange(state.width)+.5)/state.width)
            front *= math.sqrt(wave_share*SR)/np.linalg.norm(front)
            size = min(state.width,state.n-at)
            state.y[at:at+size] += project_source(
                gain*front[:size], state.obs, "specimen", "support",
                event=event if event.position_m else None)


def _render_mortise_stop(self, state):
    """Render the seated-stop impulse of a mortise lock."""
    # At a seated stop the opposite impulse excites the housing. The
    # reduced-mass transfer bounds the share of the released work.
    state.length,state.width,state._ = sorted(state.obs.specimen_dims_m,reverse=True)
    state.gauge = min(min(state.obs.specimen_dims_m),state.obs.mass_kg/(state.moving.density_kg_m3*state.length*state.width))
    flex = state.gauge*state.moving.wave_speed_m_s/math.sqrt(12*(1-state.moving.poisson**2))
    f = math.pi*flex*(state.length**-2+state.width**-2)/2
    f = min(f,SR/8)
    panel_mass = state.moving.density_kg_m3*state.length*state.width*state.gauge/4
    transfer = 4*state.mass*panel_mass/(state.mass+panel_mass)**2
    housing = compile_body_resonator(
        state.moving,
        BodyGeometrySpec(state.moving.name, "flat_table", state.obs.mass_kg,
                         (state.length, state.width, state.gauge),
                         state.gauge, "free"))
    efficiency = aperture_radiation(housing, f)
    impulse_j = np.zeros(state.n)
    clip_end = min(state.obs.duration_s, state.n / float(SR))
    for ev in state.events:
        if not (0.0 <= ev.time_s < clip_end) or ev.energy_j <= 0.0:
            continue
        at = min(state.n - 1, int(round(ev.time_s * SR)))
        impulse_j[at] += float(ev.energy_j) * transfer
    impulse = np.sqrt(SR * impulse_j)
    stop = GLOBAL_MIC_GAIN*math.sqrt(
        AIR_IMPEDANCE*efficiency/(4*math.pi))*band_filter(
            impulse,(max(20.,f/2),max(80.,2*f)),SR)
    state.y += project_gained_source(stop, state.obs, "specimen", "support")
    state.events = [replace(ev,energy_j=ev.energy_j*(1-transfer)) for ev in state.events]


def _render_item_seat(self, state):
    """Render an item seating into a spring latch."""
    item = state.obs.scene_bodies["item"]
    seats = [e for e in state.events if e.event_role == "item_seat"]
    if seats:
        state.events = [e for e in state.events if e.event_role != "item_seat"]
        item_material = resolve_si_material(material_name(item.get("material")) or state.wall.name)
        state.y += self._render_modal_impacts(state.bank, seats, state.n, item["mass_kg"], item_material, state.wall)


def _render_seated_parts(self, state):
    """Split a seat impulse between the piston face and the housing."""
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
        state.y[at:at+size] += project_source(
            GLOBAL_MIC_GAIN*front[:size], state.obs, "specimen", "support",
            event=event if event.position_m else None)
        residual.append(replace(event, energy_j=max(0., event.energy_j-radiated)))
    state.events = residual
    state.y += project_gained_source(
        self._seated_face(
            state.events, state.n, face or state.obs.specimen_dims_m,
            housing_mass, state.wall,
            state.obs.spring_damping_ns_m or 0., transfer),
        state.obs, "specimen", "support")
    if state.obs.spring_face_dims_m:
        state.y += project_gained_source(
            self._seated_face(
                state.events, state.n, state.obs.spring_face_dims_m,
                state.mass, state.moving,
                state.obs.spring_damping_ns_m or 0., 1-transfer),
            state.obs, "specimen", "support")
    state.events = [] if state.obs.spring_face_dims_m else [replace(e, energy_j=e.energy_j*(1-transfer)) for e in state.events]
