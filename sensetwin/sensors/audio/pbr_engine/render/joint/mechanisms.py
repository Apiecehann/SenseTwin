"""Joint render stages: mechanism families and finalize."""
from __future__ import annotations
import math
import numpy as np
from ...core.constants import RHO_AIR, SR
from ..constants import GLOBAL_MIC_GAIN
from ...evidence.vessels import bearing_radius
from ..kernels.soft import compliant_rubbing, limit_deformation_work
from ..kernels.modes import (
    current_listener, project_gained_source, project_source,
    statistical_power_sum,
)
from ..kernels.patches import joint_panel_pressure, patch_excitation
from ..pressure_budget import FULL_FIELD_CREDIT_SCALE
from scipy.signal import lfilter
from ...evidence.materials import material_name
from dataclasses import replace
from ...material.si.catalog import resolve_si_material

from ...core.flow import StageFinished
from .mechanisms_special import (
    _render_cork_pop,
    _render_item_seat,
    _render_mortise_stop,
    _render_seated_parts,
)


def _stage_joint_families(self, state):
    """Render the joint mechanism families."""
    if state.sub == "spring_latch":
        _render_spring_latch(self, state)
    elif _has_loaded_joint(state):
        _render_loaded_joint(self, state)
    elif len(state.obs.power_w_48k) == state.n:
        _render_joint_power(self, state)
    _render_panel_pressure(self, state)
    if state.metered_joint:
        # Reserve the discrete-event credit for the impact renderer.
        credit = state.work * (FULL_FIELD_CREDIT_SCALE / SR)
        state.y = self._budget_pressure(
            state.y, GLOBAL_MIC_GAIN**2*credit)
    state.events = state.obs.events
    if state.sub == "cork_bottle":
        _render_cork_pop(self, state)
    _update_joint_mass(self, state)
    if state.sub == "mortise_lock" and state.obs.specimen_dims_m and state.events:
        _render_mortise_stop(self, state)
    if state.sub == "spring_latch" and "item" in state.obs.scene_bodies:
        _render_item_seat(self, state)
    if state.sub in {"spring_latch", "interference_plug"} and state.obs.specimen_dims_m and state.events:
        _render_seated_parts(self, state)


def _has_loaded_joint(state):
    """Check whether the joint carries a metered or measured normal load."""
    return (len(state.obs.load_n_48k) == len(state.obs.slip_speed_48k) == state.n
            and (state.metered_joint or np.any(state.obs.load_n_48k*state.obs.slip_speed_48k)))


def _add_joint_statistical(state, track):
    """Keep independently owned diffuse joint processes as power tracks."""
    if current_listener() is None:
        state.y += track
    else:
        state.statistical.append(track)


def _render_spring_latch(self, state):
    """Render the spring-latch piston face and lid-bearing rotation."""
    if len(state.obs.travel_speed_48k) == state.n and state.obs.spring_face_dims_m:
        # Changing displaced volume drives a compact baffled piston.
        # The dashpot limits acceleration on its mechanical m/c time.
        area = math.prod(sorted(state.obs.spring_face_dims_m)[:2])
        state.mass = state.obs.spring_moving_mass_kg or state.obs.mass_kg
        state.stiffness = state.obs.spring_stiffness_n_m or 0.
        resistance = math.sqrt(state.mass*state.stiffness) + (state.obs.spring_damping_ns_m or 0.)
        pole = math.exp(-resistance/(state.mass*SR))
        accel = lfilter([(1-pole)*SR, -(1-pole)*SR], [1., -pole], state.obs.travel_speed_48k)
        piston = RHO_AIR*area*accel/(2*math.pi)
        _add_joint_statistical(state, GLOBAL_MIC_GAIN*project_source(
            piston, state.obs, "specimen", "support"))
    if len(state.obs.angular_speed_48k) == state.n and np.any(state.obs.angular_speed_48k):
        # Rotation gives actual tangential travel at the lid bearing.
        radius = bearing_radius(state.mechanism, state.obs.mass_kg, state.moving)
        bearing = replace(state.obs, slip_speed_48k=radius*state.obs.angular_speed_48k)
        _add_joint_statistical(
            state, GLOBAL_MIC_GAIN*compliant_rubbing(
                bearing, state.moving, state.obs.power_w_48k, SR,
                state.obs.seed))


def _render_loaded_joint(self, state):
    """Render a joint from its measured load and slip channels."""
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
        _render_joint_lugre(self, state, key, journal, radius, spacing, preload)
    else:
        # All elastic eigenfrequencies can lie above the audio band
        # for short stock. The moving contact still radiates locally.
        _add_joint_statistical(
            state, GLOBAL_MIC_GAIN*compliant_rubbing(
                state.obs,state.moving,state.work,SR,state.obs.seed))


def _render_joint_lugre(self, state, key, journal, radius, spacing, preload):
    """Render the LuGre bristle response and its normal-work fraction."""
    # Cap modes passed to SDT LuGre at its native 128-mode ceiling using strongest modes.
    if len(state.bank.frequency_hz) > 128:
        idx128 = np.argsort(
            np.abs(state.bank.per_event_pickup_gains[0])
            * state.bank.radiation_magnitude
        )[::-1][:128]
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
    _add_joint_statistical(state, project_gained_source(
        self._mount_pressure(vel,state.obs,radius),
        state.obs, "specimen", "support"))
    if state.obs.specimen_dims_m or state.obs.support_dims_m:
        # Normal work on the opposing summit slopes is radiated
        # locally even when the mounting panel scarcely moves.
        normal = state.work*(journal.surface_roughness_m/spacing)**2
        _add_joint_statistical(
            state, GLOBAL_MIC_GAIN*compliant_rubbing(
                state.obs,journal,normal,SR,state.obs.seed))


def _render_joint_power(self, state):
    """Render local rubbing from a power-only joint trace."""
    _add_joint_statistical(
        state, GLOBAL_MIC_GAIN*compliant_rubbing(
            state.obs,state.moving,state.obs.power_w_48k,SR,state.obs.seed))


def _render_panel_pressure(self, state):
    """Add housing panel radiation for a metered loaded joint."""
    if (not state.captive and state.sub != "tape_measure" and len(state.obs.slip_speed_48k) == state.n
            and (state.obs.specimen_dims_m or state.obs.support_dims_m)
            and (state.metered_joint or len(state.obs.load_n_48k)==state.n)):
        housing = resolve_si_material(material_name(state.obs.source_body_material) or state.moving.name)
        _add_joint_statistical(state, project_gained_source(
            GLOBAL_MIC_GAIN*joint_panel_pressure(
                state.obs,housing,state.wall,state.work,SR),
            state.obs, "specimen", "support"))


def _update_joint_mass(self, state):
    """Set the moving mass used by the remaining joint families."""
    spring = state.mechanism.get("spring_dims_m")
    state.mass = state.obs.mass_kg
    if state.sub == "ratchet_pawl" and state.obs.spring_moving_mass_kg:
        state.mass = state.obs.spring_moving_mass_kg
    elif spring:
        # Only the local portion of the actuator travels with the spring.
        state.mass = min(state.mass, state.moving.density_kg_m3*math.prod(spring))


def _stage_joint_finalize(self, state):
    """Finish the joint render."""
    if current_listener() is not None and state.statistical:
        state.y = statistical_power_sum((state.y, *state.statistical))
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
