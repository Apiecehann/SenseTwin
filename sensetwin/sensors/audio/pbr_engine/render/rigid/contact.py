"""Rigid contact stages: contact inputs and impact plan."""
from __future__ import annotations
import math
import numpy as np
import zlib
from ...physics.bodies import BodyGeometrySpec
from ...physics.impact.fields import ImpactEvent
from ...core.constants import SR
from ..constants import _CAPTIVE_RELAXATION_S
from ...physics.impact import compile_two_body_impact_plan
from ...evidence.selectors import contact_pair_names
from dataclasses import replace
from ...material.si.catalog import resolve_si_material
from ...physics.strike import resolve_strike_kinematics
from .telemetry import render_groups
from ..listener import active_listener


def _stage_contact_inputs(self, state):
    """Resolve contact geometry, materials and events."""
    if any(e.v_impact_m_s is None for e in state.obs.events):
        state.obs = replace(state.obs,events=[replace(e) for e in state.obs.events])
        resolve_strike_kinematics(state.obs)
    state.a, state.b, state.table = self._contact_geometry(state.obs)
    source, state._ = contact_pair_names(state.obs.scene_bodies)
    if state.a.is_static and state.obs.scene_bodies.get(source,{}).get("kinematic"):
        # The actuator prescribes rigid motion. Its elastic modes still have inertia.
        state.a = replace(state.a,is_static=False)
    state.guided = state.obs.mechanism_kind == "planar_guided_slide"
    state.surface = (state.b if state.guided or state.b.shape == "thin_bowl_shell" or state.a.support_boundary == "nested_in_vessel" or state.obs.is_rolling_cascade else state.table) or state.b
    if (state.obs.separate_slide_surface or
            (state.obs.primary_shape and state.a.shape == state.b.shape == "solid_block" and state.table is None and state.obs.slide_surface_material)
            or (state.obs.primary_shape and state.obs.slide_surface_material
                                     and state.obs.slide_surface_material != state.surface.material and not state.obs.is_rolling_cascade)):
        surface_mat = resolve_si_material(state.obs.slide_surface_material)
        state.dims = state.obs.slide_dims_m or state.obs.table_dims_m or (state.obs.support_length_m, .65*state.obs.support_length_m, .035*state.obs.support_length_m)
        thick_platform = state.obs.separate_slide_surface and state.a.shape == "solid_block" and state.dims[2] >= min(state.dims[:2])/4
        state.surface = BodyGeometrySpec(surface_mat.name, "solid_block" if thick_platform else "flat_table",
                                   surface_mat.density_kg_m3*math.prod(state.dims), state.dims, material_prior=surface_mat)
    if state.obs.scene_bodies and (state.obs.separate_slide_surface or state.obs.mechanism_kind in {"curved_track_roll","solid_sphere_roll_collide"}):
        support = state.obs.scene_bodies.get("support",{})
        state.dims = support.get("dims_m")
        floor = support.get("floor_dims_m")
        mesh_panel = (state.surface.shape == "flat_plate" and support.get("kinematic") and
                      "Mesh" in support.get("primitives", ()) and support.get("mass_kg"))
        if state.dims and state.surface.shape != "thin_bowl_shell" and state.obs.primary_geometry_basis!="physical_spec" and (floor or mesh_panel or state.dims[2] > 0.25 * min(state.dims[:2])):
            # A formed mesh panel's enclosing box includes air. Its measured
            # areal mass gives the equivalent flat gauge when no floor is tagged.
            state.mat = state.surface.material_prior if state.surface.material_prior is not None else resolve_si_material(state.surface.material)
            mass = support.get("mass_kg") or state.mat.density_kg_m3*math.prod(state.dims)
            gauge = min(state.dims[2], mass / (state.mat.density_kg_m3 * state.dims[0] * state.dims[1]))
            plate = floor or (state.dims[0], state.dims[1], gauge)
            state.surface = BodyGeometrySpec(state.mat.name, "flat_table", mass, plate, plate[2], "table_resting", material_prior=state.mat)
    state.mat_a = state.a.material_prior if state.a.material_prior is not None else resolve_si_material(state.a.material)
    state.mat_b = state.b.material_prior if state.b.material_prior is not None else resolve_si_material(state.b.material)
    state.events = []
    state.rail_events = []
    state.landing_events = []
    state.rail = state.obs.scene_bodies.get("guide_left", {}) or state.obs.scene_bodies.get("guide_right", {})
    for ev in state.obs.events:
        end = min(state.obs.duration_s, state.obs.n_samples / SR)
        if 0 <= ev.time_s < end and (
                ev.measured_load is not None or ev.energy_j > 0):
            # Older observations expose radius without azimuth.
            dx = ev.rel_dx_m if ev.rel_dx_m or ev.rel_dy_m else ev.rel_r_xy_m
            dy = ev.rel_dy_m
            if state.a.support_boundary == "nested_in_vessel":
                # Tracked centre offsets locate the cup lip on the bowl.
                offset = math.hypot(dx, dy)
                radius = min(state.b.radius_m, offset+state.a.radius_m)
                dx, dy = (dx*radius/offset, dy*radius/offset) if offset else (radius, 0.)
            i = math.ceil(ev.time_s*SR)-1
            on_support = i >= 0 and (
                (len(state.obs.load_n_48k) == state.obs.n_samples and state.obs.load_n_48k[i] > 0)
                or (len(state.obs.power_w_48k) == state.obs.n_samples and state.obs.power_w_48k[i] > 0))
            dest = state.rail_events if ev.event_role=="rail_clank" and state.rail.get("dims_m") else state.events
            if ev.event_role == "landing" and state.obs.mechanism_kind == "curved_track_roll" and state.table is not None:
                dest = state.landing_events
            if active_listener.get() is not None and ev.position_m is None:
                raise ValueError("A spatial strike needs position_m")
            dest.append(ImpactEvent(
                ev.time_s, ev.v_impact_m_s or 0., (dx, dy, ev.rel_dz_m),
                ev.energy_j,
                a_on_support=(on_support and state.table is not None
                              and state.b != state.table),
                contact_kd=ev.contact_kd, measured_load=ev.measured_load,
                load_intervals=ev.load_intervals, position_m=ev.position_m))
    bases = (state.obs.primary_geometry_basis, state.obs.secondary_geometry_basis)
    authored = {"physical_spec","config","usda","usd","archived_usda","collider_floor"}
    state.resolved = bool(state.obs.primary_shape and state.obs.secondary_shape and
                    (state.obs.scene_bodies or all(basis in authored for basis in bases) or
                     ("physical_spec" in bases and state.obs.reduced_contact_radius_m is not None)))


def _compile_contact_plan(self, state):
    """Compile the primary plan without rendering listener-dependent audio."""
    from ..plan_cache import compile_cached_impact

    state.plan = compile_cached_impact(
        state.mat_a, state.mat_b, state.a, state.b, state.events,
        state.table, compiler=compile_two_body_impact_plan,
        contact_kd=state.obs.contact_kd,
        pair_contact_radius_m=state.obs.reduced_contact_radius_m,
        pair_damping_scale=state.obs.source_damping_scale,
        resolved_geometry=state.resolved)
    state.n = state.obs.n_samples
    state.audio = np.zeros(state.n)
    state.seed = zlib.crc32(repr((state.a, state.surface)).encode())
    state.groups = None
    state.group_meta = {}
    state.group_reason = None
    _stage_bank_calibration(self, state)
    state.group_reason = render_groups(self, state)


def _stage_impact_plan(self, state):
    """Compile the impact plan and render it as groups or two banks."""
    _compile_contact_plan(self, state)
    _render_compiled_impacts(self, state)


def _render_compiled_impacts(self, state):
    """Render the already compiled primary and landing plans."""
    if state.groups is None and state.plan.contacts:
        _render_two_banks(self, state)
    _render_landing(self, state)


def _stage_bank_calibration(self, state):
    """The two-bank calibrations: a captive pawl and a ridged scrape."""
    if state.obs.joint_submode == "tape_measure" and state.plan.contacts:
        state.plan = replace(state.plan, body_a=self._captive_bank(state.plan.body_a),
                       body_b=self._captive_bank(state.plan.body_b))
    if state.obs.slide_submode == "ridged_scrape" and state.plan.contacts:
        # Sliding maintains a dissipative constraint across each tooth.
        # Plate point impedance loads both free banks during this contact.
        h = state.b.wall_thickness_m or min(state.b.dims_m)
        load = 8*h*h*math.sqrt(state.mat_b.density_kg_m3*state.mat_b.youngs_pa/(12*(1-state.mat_b.poisson**2)))
        state.plan = replace(
            state.plan,
            body_a=state.plan.body_a.with_damping_load(load),
            body_b=state.plan.body_b.with_damping_load(load),
        )


def _render_two_banks(self, state):
    """The remaining fallback: one native call with both banks."""
    decay = self._seating_decay(state.obs, state.plan.contacts, state.a, state.b)
    from .enclosure import prescribed_enclosure
    from .prepared import _prepare_impact

    if prescribed_enclosure(state.plan):
        prepared = _prepare_impact(self, state, state.plan, decay)
        state.audio = prepared.render(self)
        return
    native = self._principled_native(state.plan, state.n, decay)
    state.audio, state._, state._, state.pulses, state.derivatives = native
    self._radiate_contacts(state.audio, state.plan, state.pulses, state.derivatives, state.seed)


def _compile_landing_plan(state):
    """Compile a landing strike against its own two-body plan."""
    if not state.landing_events:
        return None
    tabletop = (state.table.material_prior
                or resolve_si_material(state.table.material))
    from ..plan_cache import compile_cached_impact

    return compile_cached_impact(
        state.mat_a, tabletop, state.a, state.table, state.landing_events,
        compiler=compile_two_body_impact_plan)


def _render_landing(self, state):
    """A landing strike keeps its own two-body plan."""
    landing_plan = _compile_landing_plan(state)
    if landing_plan is None:
        return
    seating = np.ones(state.n)
    landing_audio, state._, state._, state.pulses, state.derivatives = (
        self._principled_native(landing_plan, state.n, seating))
    self._radiate_contacts(
        landing_audio, landing_plan, state.pulses, state.derivatives,
        state.seed)
    state.audio += landing_audio
