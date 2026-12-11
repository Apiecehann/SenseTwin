"""Joint render stages: setup, beams and mode choices."""
from __future__ import annotations
import numpy as np
from ...physics.bodies import BodyGeometrySpec
from ..constants import GLOBAL_MIC_GAIN, _CAPTIVE_RELAXATION_S
from ...physics.bank import ModalBank
from ...core.constants import SR
from ...physics.modal.plate import _table_modes, cantilever_bank
from ...physics.body import compile_body_resonator
from ...evidence.selectors import contact_pair_names
from ..kernels.patches import joint_panel_pressure
from ..kernels.modes import (
    current_listener, project_gained_source, statistical_power_sum,
)
from ...evidence.materials import material_name
from dataclasses import replace
from ...material.si.catalog import resolve_si_material

from ...core.flow import StageFinished


def _stage_joint_setup(self, state):
    """Resolve joint submode materials and fixture bank."""
    state.n = state.obs.n_samples
    state.sub = state.obs.joint_submode
    state.statistical = []
    if state.sub in {"wood_drawer", "tape_measure"}:
        tool = "strip" if state.sub == "tape_measure" else "planar"
        guide = replace(state.obs, mechanism_kind="planar_guided_slide", slide_submode=tool)
        if state.sub=="wood_drawer" and state.obs.specimen_dims_m and len(state.obs.slip_speed_48k)==state.n and len(state.obs.load_n_48k)==state.n:
            state.moving = resolve_si_material(state.obs.primary_material)
            power = state.obs.contact_mu*state.obs.load_n_48k*np.abs(state.obs.slip_speed_48k)
            panel_fraction = state.obs.contact_mu**2/(1+state.obs.contact_mu**2)
            if len(state.obs.power_w_48k)==state.n:
                power = np.minimum(power, np.maximum(state.obs.power_w_48k, 0.))
            rail_work = (1-panel_fraction)*power
            guide = replace(guide, power_w_48k=rail_work)
            signal, meta = self._render_principled_rigid_contact(guide)
            power *= panel_fraction
            panel = GLOBAL_MIC_GAIN*joint_panel_pressure(
                state.obs, state.moving,
                resolve_si_material(state.obs.secondary_material), power, SR)
            panel = project_gained_source(
                panel, state.obs, "specimen", "support")
            if current_listener() is None:
                combined = signal.astype(np.float64) + panel
            else:
                combined = statistical_power_sum((signal, panel))
            if len(state.obs.power_w_48k)==state.n:
                combined = self._budget_pressure(combined, GLOBAL_MIC_GAIN**2*self._contact_credit(state.obs))
            signal = (0.95 * np.tanh(combined / 0.95)).astype(np.float32)
        else:
            signal, meta = self._render_principled_rigid_contact(guide)
        meta["mechanism"] = "joint_" + state.sub
        raise StageFinished((np.asarray(signal, dtype=np.float32), meta))


def _stage_joint_beams(self, state):
    """Resolve cantilever beams and captive fields."""
    state.moving = resolve_si_material(state.obs.primary_material)
    state.wall = resolve_si_material(state.obs.secondary_material)
    if state.sub in {"screw_thread", "mortise_lock"} and len(state.obs.load_n_48k) == len(state.obs.slip_speed_48k) == state.n:
        raise StageFinished((self._render_captive_slide(state.obs, state.moving, state.wall)))
    state.y = np.zeros(state.n)
    name, state._ = contact_pair_names(state.obs.scene_bodies)
    state.mechanism = state.obs.scene_bodies.get(name,{})
    if state.sub == "cantilever_pluck":
        dimensions = state.obs.beam_dims_m or state.mechanism.get("beam_dims_m")
        if dimensions:
            state.length,state.width,state.gauge = sorted(dimensions,reverse=True)
            state.stiffness = state.mechanism.get("beam_stiffness_n_m")
            if not state.obs.beam_dims_m and state.stiffness:
                state.length = min(state.length,(state.moving.youngs_pa*state.width*state.gauge**3/(4*state.stiffness))**(1/3))
                dimensions = (state.length,state.width,state.gauge)
            blade_mass = state.moving.density_kg_m3*state.length*state.width*state.gauge
            # Root compliance transmits shear into the clamp. Convert either force-drive
            # damping (N*s/m) or acceleration-drive damping (s^-1 * blade_mass) cleanly.
            damping = state.obs.beam_damping_ns_m
            if damping is None:
                damping = state.mechanism.get("beam_damping_ns_m")
            if damping is None:
                accel_damp = state.mechanism.get("beam_damping_accel_s_inv")
                damping = float(accel_damp) * blade_mass if accel_damp is not None else 0.0
            beam = cantilever_bank(state.moving,dimensions,state.length,blade_mass,damping)
            state.y = self._pluck_pressure(state.obs,beam,state.moving,state.length,state.width,state.gauge)
            raise StageFinished(((.95*np.tanh(GLOBAL_MIC_GAIN*state.y/.95)).astype(np.float32), {
                "mechanism":state.sub,"modes_hz":beam.frequency_hz.tolist(),"free_span_m":state.length}))
        beam = cantilever_bank(state.moving,None,state.obs.support_length_m,state.obs.mass_kg,state.obs.contact_kd)
        tip = self._render_modal_impacts(beam,state.obs.events,state.n,state.obs.mass_kg,state.moving,state.wall)
        raise StageFinished(((.95*np.tanh(.5*tip/.95)).astype(np.float32), {"mechanism":state.sub,"modes_hz":beam.frequency_hz.tolist()}))
    state.bank = self._fixture_bank(state.obs, state.wall)
    if state.obs.specimen_dims_m:
        dims = state.obs.specimen_dims_m
        state.moving = resolve_si_material(material_name(state.obs.source_body_material) or state.moving.name)
        if state.sub == "ratchet_pawl":
            def plate(envelope, mass):
                length, width, depth = sorted(envelope, reverse=True)
                gauge = min(depth, mass/(state.moving.density_kg_m3*length*width))
                body = BodyGeometrySpec(state.moving.name, "flat_plate", mass, (length, width, gauge), gauge)
                modes = compile_body_resonator(state.moving, body)
                # Unresolved tooth position: RMS of sin(m*pi*x/L) sin(n*pi*y/W)
                # over the plate. Average the normal force across the pawl face.
                face = sorted(state.obs.spring_face_dims_m or (0., 0.))[:2]
                pickup = [.5*np.sinc(m*face[0]/(2*length))*np.sinc(n*face[1]/(2*width))
                          for m, n, _ in _table_modes(state.moving, body)]
                return replace(modes, per_event_pickup_gains=np.asarray([pickup]))

            base_mass = float((state.mechanism.get("rigid_body_masses_kg") or {}).get("base") or state.obs.mass_kg)
            source = plate(dims, base_mass)
            state.bank = self._captive_bank(state.bank)
            travel = (state.mechanism.get("joint_links") or {}).get("travel") or {}
            if travel.get("dims_m") and travel.get("mass_kg"):
                # The rail and fixture react together against the carriage.
                rail = self._captive_bank(source)
                state.bank = ModalBank(
                    np.r_[rail.frequency_hz, state.bank.frequency_hz],
                    np.r_[rail.rt60_s, state.bank.rt60_s],
                    np.r_[rail.mass_kg, state.bank.mass_kg],
                    np.r_[rail.radiation_gain, state.bank.radiation_gain],
                    np.column_stack(
                        (rail.per_event_pickup_gains,
                         state.bank.per_event_pickup_gains)),
                    rail.labels + state.bank.labels,
                    np.r_[rail.loss_eta, state.bank.loss_eta])
                source = plate(travel["dims_m"], travel["mass_kg"])
            source = self._captive_bank(source, state.obs.spring_damping_ns_m or 0., state.obs.spring_stiffness_n_m or 0.)
        else:
            shape = "flat_plate" if state.obs.primary_shape == "flat_plate" else "solid_block"
            body = BodyGeometrySpec(state.moving.name, shape, state.obs.mass_kg, dims)
            source = compile_body_resonator(state.moving, body)
        # Both contact ports receive the same impulse. Their opposite
        # tractions drive their respective modal masses and radiation.
        state.bank = ModalBank(
            np.r_[source.frequency_hz, state.bank.frequency_hz],
            np.r_[source.rt60_s, state.bank.rt60_s],
            np.r_[source.mass_kg, state.bank.mass_kg],
            np.r_[source.radiation_gain, state.bank.radiation_gain],
            np.column_stack(
                (-source.per_event_pickup_gains,
                 state.bank.per_event_pickup_gains)),
            source.labels + state.bank.labels,
            np.r_[source.loss_eta, state.bank.loss_eta])


def _stage_joint_modes(self, state):
    """Resolve captive, metered and guided mode flags."""
    state.captive = state.sub in {"spring_latch", "interference_plug", "ratchet_pawl", "cork_bottle"}
    if state.sub == "ratchet_pawl" and not state.obs.specimen_dims_m:
        state.bank = self._captive_bank(state.bank, state.obs.spring_damping_ns_m or 0., state.obs.spring_stiffness_n_m or 0.)
    elif state.sub in {"spring_latch", "interference_plug", "cork_bottle", "screw_thread", "mortise_lock"}:
        state.bank = self._captive_bank(state.bank, state.obs.spring_damping_ns_m or 0.)
    state.metered_joint = state.sub in {"hinge","screw_thread","mortise_lock"} and len(state.obs.power_w_48k)==state.n
    if state.metered_joint:
        state.work = np.maximum(state.obs.power_w_48k, 0.)
        if state.sub == "hinge" and len(state.obs.load_n_48k)==len(state.obs.slip_speed_48k)==state.n:
            state.work = np.minimum(state.work, state.obs.contact_mu*state.obs.load_n_48k*abs(state.obs.slip_speed_48k))
    elif len(state.obs.load_n_48k)==len(state.obs.slip_speed_48k)==state.n:
        state.work = state.obs.contact_mu*state.obs.load_n_48k*abs(state.obs.slip_speed_48k)
    if state.captive and len(state.obs.power_w_48k) == state.n and len(state.obs.load_n_48k) == len(state.obs.slip_speed_48k) == state.n:
        state.work = np.minimum(state.work, state.obs.power_w_48k)
