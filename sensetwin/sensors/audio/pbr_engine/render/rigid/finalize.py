"""Rigid contact finalize: seam, rolling share, surfaces and rail."""
from __future__ import annotations

import math
import numpy as np
from ...physics.bodies import BodyGeometrySpec
from ...core.constants import SR
from ..constants import GLOBAL_MIC_GAIN
from ...physics.slide import compile_two_body_slide_plan
from ...physics.impact import compile_two_body_impact_plan
from ...evidence.materials import material_name
from dataclasses import replace
from ...material.si.catalog import resolve_si_material


def _stage_contact_finalize(self, state):
    """Finish the rigid contact render."""
    if len(state.power) == state.n and np.any(state.power > 0):
        if len(state.speed) != state.n:
            _recover_speed_from_power(state)
        if state.slide is None:
            state.slide = _compile_slide(state)
        normal_share = _rolling_normal_share(state) if state.rolling else None
        apply_pw_share = _apply_pw_share(state)
        if state.is_seam_cross and state.seam_before is not None:
            _finalize_seam(self, state, apply_pw_share)
        for surface_plan, work in _surface_plans(state):
            _render_surface(self, state, surface_plan, work,
                            apply_pw_share, normal_share)
    _finalize_rail(self, state)
    if state.guided and state.measured_power:
        credit = self._contact_credit(state.obs)
        state.audio = self._budget_pressure(state.audio, credit)
    audio = (GLOBAL_MIC_GAIN*state.audio).astype(np.float32)
    return audio, _contact_meta(state)


def _recover_speed_from_power(state):
    """Recover speed when only power and load were metered."""
    static_load = state.moving.mass_kg*9.81
    denom_load = np.where(state.load_48k > 0., state.load_48k, static_load)
    denom = np.maximum(state.friction_mu * denom_load, 1.e-12)
    state.speed = state.power / denom


def _compile_slide(state):
    """Compile the primary slide plan."""
    return compile_two_body_slide_plan(
        state.mov_mat, state.surf_mat,
        state.moving, state.surface, state.slide_mu, support_table=state.table,
        rolling=state.rolling, guided=state.guided,
        fixture_mass_kg=state.fixture_mass,
        contact_kd=state.slide_kd, smooth_patch=state.smooth_patch,
        edge_contact=state.edge_contact, preload_n=state.preload,
        slider_material=state.slider_stock(),
        rolling_friction_m=state.roll_fric, roll_radius_m=state.roll_rad,
    )


def _apply_pw_share(state):
    """Check whether the plan's plate-work share should scale the drive."""
    scene = state.obs.scene_bodies
    guided = state.guided
    rolling = (state.rolling and not state.obs.is_rolling_cascade
               and state.obs.primary_geometry_basis != "physical_spec")
    return bool(scene and state.obs.contact_kd and (guided or rolling))


def _rolling_normal_share(state):
    """Split metered rolling power between normal travel and slip."""
    static_load = np.full(state.n, state.moving.mass_kg * 9.81)
    load_eff = state.load_48k if state.has_load else static_load
    has_travel = len(state.obs.travel_speed_48k) == state.n
    trav_eff = np.abs(state.obs.travel_speed_48k) if has_travel else state.speed
    normal_share = None
    if state.measured_power:
        rolling_fraction = state.slide.rolling_work_fraction
        traction_work = (rolling_fraction * state.slide.mu
                         * load_eff * state.speed)
        share = 1.0 - state.power / np.maximum(traction_work, 1.e-12)
        normal_share = np.clip(share, 0.0, 1.0)
        normal_share *= _rolling_arc_gate(state, trav_eff, load_eff)
        if state.roll_fric and state.obs.scene_bodies:
            # Measured power already includes rolling resistance torque work.
            roll_radius = max(state.slide.roll_radius_m, 1.0e-9)
            torque_work = load_eff * trav_eff * state.roll_fric / roll_radius
            torque_frac = torque_work / np.maximum(state.power, 1.0e-15)
            torque_frac = np.clip(torque_frac, 0.0, 1.0)
            normal_share = np.maximum(normal_share, torque_frac)
    if not state.measured_power or _mobile_panel(state):
        # With both kinematic ports on a mobile panel, split its metered
        # work using relative rolling and material slip.
        normal_work = trav_eff * state.slide.roll_slope
        slip_work = state.slide.mu * state.slip_48k
        normal_share = normal_work / np.maximum(normal_work + slip_work, 1.e-12)
    return normal_share


def _rolling_arc_gate(state, trav_eff, load_eff):
    """Build the rolling arc over one radius and reset it at stops."""
    travel_arc = np.cumsum(trav_eff / SR)
    stopped = (trav_eff <= 1.0e-6) | (load_eff <= 0.0) | (state.power <= 0.0)
    origin = np.maximum.accumulate(np.where(~stopped, 0.0, travel_arc))
    roll_radius = max(state.slide.roll_radius_m, 1.0e-9)
    return -np.expm1(-(travel_arc - origin) / roll_radius)


def _mobile_panel(state):
    """Check the mobile tabletop condition for the rolling split."""
    movable = state.surface.shape in {"flat_plate", "flat_table"}
    geometry = (state.surface.support_boundary == "table_resting"
                and not state.surface.is_static)
    slip = len(state.obs.slip_speed_48k) == state.n
    return (movable and not state.fixture_mass and geometry
            and state.has_load and slip)


def _finalize_seam(self, state, apply_pw_share):
    """Render the dual-panel seam with per-panel plans."""
    before = state.seam_before
    parts = state.obs.scene_bodies.get("support", {}).get("bound_parts", ())
    m0_name = state.mat_a.name
    if len(state.obs.seam_panel_materials) >= 1:
        m0_name = state.obs.seam_panel_materials[0]
    m0 = resolve_si_material(m0_name)
    kd0 = state.slide_kd
    if len(state.obs.seam_panel_kd) >= 1:
        kd0 = state.obs.seam_panel_kd[0]
    panel0 = _seam_panel_geometry(state, m0, parts)
    panel0_plan = _seam_plan(state, m0, panel0, state.seam_mu0, kd0)
    fraction0 = _seam_fraction(state, before)
    p0_work = state.power*fraction0
    if apply_pw_share:
        p0_work = p0_work*panel0_plan.plate_work_share
    if np.any(p0_work > 0.0):
        friction = self._principled_slide(
            state.obs, panel0_plan, state.speed, p0_work, state.seed,
            signed_speed=state.signed_speed)
        state.audio += _seam_unload(state, friction, before, panel0_plan)
    if len(state.obs.seam_panel_materials) >= 2:
        m1 = resolve_si_material(state.obs.seam_panel_materials[1])
        kd1 = state.slide_kd
        if len(state.obs.seam_panel_kd) >= 2:
            kd1 = state.obs.seam_panel_kd[1]
        panel1 = _seam_panel_geometry(state, m1, parts)
        state.slide = _seam_plan(state, m1, panel1, state.seam_mu1, kd1)
    state.power = state.power*(1.-fraction0)


def _seam_fraction(state, before):
    """Share of the current power delivered to the first panel."""
    if not state.has_load:
        return before
    return np.divide(before*state.seam_mu0, state.mu_t,
                     out=np.zeros(state.n), where=state.mu_t > 0)


def _seam_panel_geometry(state, mat, parts):
    """Build the panel geometry for one seam material."""
    dims = state.surface.dims_m
    for part in parts:
        if material_name(part.get("material")) == mat.name:
            dims = part["dims_m"]
            break
    mass = mat.density_kg_m3*math.prod(dims)
    return replace(state.surface, shape="flat_plate", dims_m=dims,
                   wall_thickness_m=dims[2], material=mat.name, mass_kg=mass,
                   material_prior=mat)


def _seam_plan(state, mat, panel, mu, contact_kd):
    """Compile one seam-panel slide plan."""
    return compile_two_body_slide_plan(
        state.mov_mat, mat, state.moving, panel, mu,
        support_table=state.table, rolling=False, guided=True,
        contact_kd=contact_kd, smooth_patch=state.smooth_patch,
        edge_contact=state.edge_contact, preload_n=state.preload,
        slider_material=state.slider_stock(),
    )


def _seam_unload(state, field, overlap, panel_plan):
    """Release residual traction at the panel's contact bandwidth."""
    samples = np.arange(state.n)
    last_touch = np.maximum.accumulate(np.where(overlap > 0., samples, 0))
    corner = panel_plan.release_corner_hz or panel_plan.cutoff_hz
    return field*np.exp((-2*math.pi*corner/SR)*(samples-last_touch))


def _surface_plans(state):
    """Build the (plan, work) pairs for the split or single surface."""
    if state.split >= state.n:
        return ((state.slide, state.power),)
    lower = compile_two_body_slide_plan(
        state.mov_mat, state.mat_b, state.moving, state.b, state.obs.contact_mu,
        support_table=state.table, rolling=state.rolling, guided=state.guided,
        contact_kd=state.obs.contact_kd)
    upper_drive = np.arange(state.n) < state.split
    return ((state.slide, state.power*upper_drive),
            (lower, state.power*(~upper_drive)))


def _render_surface(self, state, surface_plan, work, apply_pw_share,
                    normal_share):
    """Render one slide surface and unload at a seam crossing."""
    if apply_pw_share:
        work = work * surface_plan.plate_work_share
    if not np.any(work > 0.):
        return
    friction = self._principled_slide(
        state.obs, surface_plan, state.speed, work, state.seed,
        normal_share, signed_speed=state.signed_speed)
    if state.is_seam_cross:
        overlap = 1.-state.seam_before
        friction = _seam_unload(state, friction, overlap, surface_plan)
    if state.rolling:
        state.audio += np.where(work > 0., friction, 0.)
    else:
        state.audio += friction


def _finalize_rail(self, state):
    """Render rail strikes and rail friction for a guided slide."""
    if not (state.guided and state.rail.get("dims_m")
            and (state.rail_loaded or state.rail_events)):
        return
    rail_name = material_name(state.rail.get("material")) or "steel"
    state.mat = resolve_si_material(rail_name)
    state.dims = tuple(sorted(state.rail["dims_m"], reverse=True))
    rail_mass = state.mat.density_kg_m3*math.prod(state.dims)
    geom = BodyGeometrySpec(state.mat.name, "flat_plate", rail_mass, state.dims)
    _render_rail_impacts(self, state, geom)
    if state.rail_loaded and np.any(state.rail_work):
        rp = compile_two_body_slide_plan(
            state.mov_mat, state.mat, state.moving, geom, state.rail_mu,
            contact_kd=state.params.get("contact_kd"), guided=True,
            smooth_patch=True, preload_n=state.preload,
            slider_material=state.slider_stock())
        work = state.rail_work*rp.plate_work_share
        rail_obs = replace(state.obs, load_n_48k=state.obs.rail_load_n_48k)
        state.audio += self._principled_slide(
            rail_obs, rp, state.speed, work, state.seed,
            signed_speed=state.signed_speed)


def _render_rail_impacts(renderer, state, geom):
    prepared = getattr(state, "prepared_rail", None)
    if prepared is not None:
        state.audio += prepared.render(renderer)
    elif state.rail_events:
        strikes = _compile_rail_strikes(state, geom, state.mat)
        native = renderer._principled_native(
            strikes, state.n, np.ones(state.n))
        rail_audio, state._, state._, state.pulses, state.derivatives = native
        renderer._radiate_contacts(
            rail_audio, strikes, state.pulses, state.derivatives, state.seed)
        state.audio += rail_audio


def _compile_rail_strikes(state, geom, material):
    return compile_two_body_impact_plan(
        state.mov_mat, material, state.moving, geom, state.rail_events)


def _contact_meta(state):
    """Build the rigid-contact metadata payload."""
    meta = {
        "mechanism": state.obs.mechanism_kind,
        "primary_material": state.obs.primary_material,
        "secondary_material": state.obs.secondary_material,
        "slide_surface_material": state.surface.material,
        "events_count": (len(state.plan.contacts) + len(state.rail_events)
                         + len(state.landing_events)),
        "resolved_geometry": state.resolved,
        "resolved_contact": state.plan.resolved_contact,
        "modes_hz_top5": state.plan.body_b.frequency_hz[:5].tolist(),
        "contact_kd": state.obs.contact_kd,
        "tau_c_s": [c.law.tau_c_s for c in state.plan.contacts],
    }
    meta.update(_plan_meta(state))
    if state.guided:
        meta["mechanism"] = f"planar_slide_{state.obs.slide_submode}"
    if "air_column" in state.plan.body_b.labels:
        column = state.plan.body_b.labels.index("air_column")
        gains = state.plan.body_b.per_event_pickup_gains[:, column]
        meta["strike_zones"] = [
            "inner_floor" if abs(g) > 1.0e-12 else "rim" for g in gains]
    return meta


def _plan_meta(state) -> dict:
    """How the events were rendered, and why when they were not grouped."""
    if state.groups is None:
        meta = {"contact_plan": "two_bank"}
        if state.group_reason:
            meta["two_bank_reason"] = state.group_reason
        return meta
    return {"contact_plan": "group",
            "groups": state.group_meta.get("groups")}
