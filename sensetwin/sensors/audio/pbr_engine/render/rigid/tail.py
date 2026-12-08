"""Rigid contact stages: slide, meter and finalize."""
from __future__ import annotations
import math
import numpy as np
from ...physics.bodies import BodyGeometrySpec
from ..constants import GLOBAL_MIC_GAIN, _CAPTIVE_RELAXATION_S
from ...core.constants import SR
from ...physics.impact import compile_two_body_impact_plan
from ...physics.slide import compile_two_body_slide_plan
from ...evidence.selectors import contact_pair_names, contact_parameters
from ...evidence.materials import material_name
from dataclasses import replace
from ...material.si.catalog import resolve_si_material

from ...core.flow import StageFinished


def _stage_slide_fields(self, state):
    """Resolve rolling, slide and friction fields."""
    state.rolling = state.obs.mechanism_kind in {"solid_sphere_roll_collide", "curved_track_roll", "heavy_disc_precession"} or state.obs.is_rolling_cascade
    state.moving = state.b if state.obs.slide_body_is_secondary else state.a
    state.slide_mu = state.obs.contact_mu if state.obs.slide_mu_override is None else state.obs.slide_mu_override
    state.split = state.n
    if state.obs.separate_slide_surface and not state.rolling:
        # Only a landing transfers the slider. A lateral collision with
        # another body leaves the original supporting surface in use.
        landing = min((e.time_s for e in state.obs.events if e.energy_j > 0 and
                       ("landing" in e.event_role or
                        (e.event_role == "primary" and state.b.shape in {"flat_plate", "porous_mat"}))),
                      default=state.obs.duration_s)
        state.split = min(state.n, max(0, math.ceil(landing*SR)))
    state.friction_mu = state.slide_mu if state.split == state.n else np.where(np.arange(state.n) < state.split, state.slide_mu, state.obs.contact_mu)
    raw_speed = state.obs.travel_speed_48k if state.rolling else state.obs.slip_speed_48k
    state.signed_speed = np.asarray(raw_speed, dtype=np.float64) if len(raw_speed) == state.n else None
    state.speed = np.abs(raw_speed)
    state.slip_48k = np.abs(state.obs.slip_speed_48k) if len(state.obs.slip_speed_48k) == state.n else np.zeros(state.n)
    state.power = np.maximum(state.obs.power_w_48k, 0.)
    state.measured_power = len(state.power) == state.n
    state.has_load = len(state.obs.load_n_48k) == state.n
    state.load_48k = np.maximum(state.obs.load_n_48k, 0.) if state.has_load else np.zeros(state.n)
    state.smooth_patch = self._smooth_contact_patch(state.obs)
    state.preload = state.obs.initial_contact_load_n
    state.edge_contact = bool(
        state.obs.scene_bodies and state.obs.primary_geometry_basis != "physical_spec"
        and (state.obs.slide_submode in {"spatula", "ridged_scrape"} or state.obs.mechanism_kind == "curved_track_roll")
    )


def _stage_slide_render(self, state):
    """Render the slide and rail work share."""
    state.slide_kd = (
        state.obs.contact_kd
        if (state.obs.contact_kd and (state.smooth_patch or state.obs.scene_bodies and state.obs.primary_geometry_basis != "physical_spec"))
        else None
    )
    state.roll_rad = (state.obs.primary_radius_m or state.obs.rolling_radius_m or state.moving.radius_m) if state.rolling else None
    state.roll_fric = (state.obs.rolling_friction_m if (state.obs.rolling_friction_m is not None and not state.obs.is_rolling_cascade) else None)
    state.slide = None
    state.is_seam_cross = bool(state.guided and state.obs.slide_submode == "seam_cross")
    state.seam_before = None
    state.seam_mu0 = state.obs.seam_panel_mu[0] if len(state.obs.seam_panel_mu) >= 1 else state.slide_mu
    state.seam_mu1 = state.obs.seam_panel_mu[1] if len(state.obs.seam_panel_mu) >= 2 else state.slide_mu
    state.mov_mat = state.moving.material_prior if (state.moving.material_prior is not None and state.moving.material_prior.name == state.moving.material) else resolve_si_material(state.moving.material)
    state.surf_mat = state.surface.material_prior if (state.surface.material_prior is not None and state.surface.material_prior.name == state.surface.material) else resolve_si_material(state.surface.material)
    state.fixture_mass = math.inf if state.obs.scene_bodies.get("support", {}).get("kinematic") else 0.
    def slider_stock():
        stock = material_name(state.obs.source_body_material) if state.smooth_patch and state.obs.source_body_material else None
        return resolve_si_material(stock) if stock else state.mov_mat
    state.slider_stock = slider_stock
    if state.is_seam_cross:
        if len(state.obs.seam_fraction_48k) == state.n:
            state.seam_before = 1.-state.obs.seam_fraction_48k
        elif len(state.obs.seam_state_48k) == state.n:
            state.seam_before = state.obs.seam_state_48k == 0
        else:
            crossing = min((e.time_s for e in state.obs.events if e.event_role == "seam_tick"), default=state.obs.duration_s)
            state.seam_before = np.arange(state.n) < math.ceil(crossing * SR)
    state.rail_work = np.zeros(0)
    state.rail_loaded = state.guided and state.rail.get("dims_m") and len(state.obs.rail_load_n_48k)==state.n and len(state.speed)==state.n
    if state.rail_loaded:
        rail_name = "guide_left" if state.obs.scene_bodies.get("guide_left") else "guide_right"
        source_name, state._ = contact_pair_names(state.obs.scene_bodies)
        state.params = contact_parameters(state.obs.contact_materials, (source_name, rail_name), state.obs.scene_bodies)
        state.rail_mu = state.params.get("contact_mu", state.slide_mu)
        state.rail_work = np.maximum(0., state.obs.rail_load_n_48k)*state.speed*state.rail_mu
    if state.guided and state.has_load and len(state.speed) == state.n:
        state.mu_t = (state.seam_before*state.seam_mu0 + (1.-state.seam_before)*state.seam_mu1
                if state.seam_before is not None else state.slide_mu)
        floor_work = state.mu_t*state.load_48k*state.speed
        if state.measured_power:
            demand = floor_work + state.rail_work if state.rail_loaded else floor_work
            fraction = np.minimum(1., np.divide(state.power, demand, out=np.zeros(state.n), where=demand>0))
            if state.rail_loaded:
                state.rail_work *= fraction
            floor_work *= fraction
        state.power = floor_work
    elif state.rolling and not state.measured_power and state.has_load and (len(state.speed) == state.n or len(state.obs.slip_speed_48k) == state.n):
        # Compute both normal rolling work and tangential slip work BEFORE testing positive power,
        # so pure slip at zero center travel is never silently dropped!
        state.slide = compile_two_body_slide_plan(
            state.mov_mat, state.surf_mat,
            state.moving, state.surface, state.slide_mu, support_table=state.table, rolling=True, guided=False, fixture_mass_kg=state.fixture_mass,
            contact_kd=state.slide_kd, smooth_patch=state.smooth_patch, edge_contact=state.edge_contact, preload_n=state.preload,
            slider_material=state.slider_stock(),
            rolling_friction_m=state.roll_fric, roll_radius_m=state.roll_rad,
        )
        trav = state.speed if len(state.speed) == state.n else np.zeros(state.n)
        normal_work_roll = trav * state.slide.roll_slope
        state.power = state.load_48k * (normal_work_roll + state.slide.mu * state.slip_48k)
        state.speed = np.where(trav > 0.0, trav, state.slip_48k)
    elif state.rolling and state.measured_power and len(state.obs.slip_speed_48k) == state.n:
        # Even with a measured power meter, pure-slip rolling at zero center travel drives asperities via slip!
        trav = state.speed if len(state.speed) == state.n else np.zeros(state.n)
        state.speed = np.where(trav > 0.0, trav, state.slip_48k)
    elif not state.measured_power and state.has_load and len(state.speed) == state.n:
        state.power = np.maximum(0., state.friction_mu * state.load_48k * state.speed)


def _stage_contact_finalize(self, state):
    """Finish the rigid contact render."""
    if len(state.power) == state.n and np.any(state.power > 0):
        if len(state.speed) != state.n:
            denom_load = np.where(state.load_48k > 0., state.load_48k, state.moving.mass_kg*9.81)
            state.speed = state.power / np.maximum(state.friction_mu * denom_load, 1.e-12)
        if state.slide is None:
            state.slide = compile_two_body_slide_plan(
                state.mov_mat, state.surf_mat,
                state.moving, state.surface, state.slide_mu, support_table=state.table, rolling=state.rolling, guided=state.guided, fixture_mass_kg=state.fixture_mass,
                contact_kd=state.slide_kd, smooth_patch=state.smooth_patch, edge_contact=state.edge_contact, preload_n=state.preload,
                slider_material=state.slider_stock(),
                rolling_friction_m=state.roll_fric, roll_radius_m=state.roll_rad,
            )
        normal_share = None
        if state.rolling:
            load_eff = state.load_48k if state.has_load else np.full(state.n, state.moving.mass_kg * 9.81)
            trav_eff = np.abs(state.obs.travel_speed_48k) if len(state.obs.travel_speed_48k) == state.n else state.speed
            if state.measured_power:
                traction_work = state.slide.rolling_work_fraction * state.slide.mu * load_eff * state.speed
                normal_share = np.clip(1.0 - state.power / np.maximum(traction_work, 1.e-12), 0.0, 1.0)
                # Build rolling arc over one radius; reset cleanly at any observed stop or contact loss!
                travel_arc = np.cumsum(trav_eff / SR)
                stopped = (trav_eff <= 1.0e-6) | (load_eff <= 0.0) | (state.power <= 0.0)
                origin = np.maximum.accumulate(np.where(~stopped, 0.0, travel_arc))
                normal_share *= -np.expm1(-(travel_arc - origin) / max(state.slide.roll_radius_m, 1.0e-9))
                if state.roll_fric and state.obs.scene_bodies:
                    # Measured total power already includes rolling resistance torque work F_n * v * b / R.
                    torque_work = load_eff * trav_eff * state.roll_fric / max(state.slide.roll_radius_m, 1.0e-9)
                    torque_frac = np.clip(torque_work / np.maximum(state.power, 1.0e-15), 0.0, 1.0)
                    normal_share = np.maximum(normal_share, torque_frac)
            if not state.measured_power or (state.surface.shape in {"flat_plate", "flat_table"} and not state.fixture_mass
                                      and state.surface.support_boundary == "table_resting" and not state.surface.is_static
                                      and state.has_load and len(state.obs.slip_speed_48k) == state.n):
                # With both kinematic ports on a mobile panel, split its
                # metered work using relative rolling and material slip.
                normal_work = trav_eff * state.slide.roll_slope
                normal_share = normal_work / np.maximum(normal_work + state.slide.mu * state.slip_48k, 1.e-12)
        apply_pw_share = bool(
            state.obs.scene_bodies and state.obs.contact_kd
            and (state.guided or (state.rolling and not state.obs.is_rolling_cascade and state.obs.primary_geometry_basis != "physical_spec"))
        )
        if state.is_seam_cross and state.seam_before is not None:
            # Dual-panel seam: honor per-panel materials/mu/kd and apply plate_work_share symmetrically to BOTH panels!
            before = state.seam_before
            def unload_patch(field, overlap, panel_plan):
                # The moving contact port loses coupling to a panel after
                # the last asperity leaves it. Release its residual traction
                # at the same contact bandwidth used during loading.
                samples = np.arange(state.n)
                last_touch = np.maximum.accumulate(np.where(overlap > 0., samples, 0))
                corner = panel_plan.release_corner_hz or panel_plan.cutoff_hz
                return field*np.exp((-2*math.pi*corner/SR)*(samples-last_touch))

            parts = state.obs.scene_bodies.get("support", {}).get("bound_parts", ())
            def panel_geometry(mat):
                dims = next((part["dims_m"] for part in parts
                             if material_name(part.get("material")) == mat.name), state.surface.dims_m)
                return replace(state.surface, shape="flat_plate", dims_m=dims, wall_thickness_m=dims[2],
                               material=mat.name, mass_kg=mat.density_kg_m3*math.prod(dims), material_prior=mat)
            m0_name = state.obs.seam_panel_materials[0] if len(state.obs.seam_panel_materials) >= 1 else state.mat_a.name
            m0 = resolve_si_material(m0_name)
            kd0 = state.obs.seam_panel_kd[0] if len(state.obs.seam_panel_kd) >= 1 else state.slide_kd
            panel0 = panel_geometry(m0)
            panel0_plan = compile_two_body_slide_plan(
                state.mov_mat, m0, state.moving, panel0, state.seam_mu0,
                support_table=state.table, rolling=False, guided=True,
                contact_kd=kd0, smooth_patch=state.smooth_patch, edge_contact=state.edge_contact, preload_n=state.preload,
                slider_material=state.slider_stock(),
            )
            fraction0 = (np.divide(before*state.seam_mu0, state.mu_t, out=np.zeros(state.n), where=state.mu_t>0)
                         if state.has_load else before)
            p0_work = state.power*fraction0*(panel0_plan.plate_work_share if apply_pw_share else 1.)
            if np.any(p0_work > 0.0):
                friction = self._principled_slide(state.obs, panel0_plan, state.speed, p0_work, state.seed, signed_speed=state.signed_speed)
                state.audio += unload_patch(friction, before, panel0_plan)
            if len(state.obs.seam_panel_materials) >= 2:
                m1 = resolve_si_material(state.obs.seam_panel_materials[1])
                kd1 = state.obs.seam_panel_kd[1] if len(state.obs.seam_panel_kd) >= 2 else state.slide_kd
                panel1 = panel_geometry(m1)
                state.slide = compile_two_body_slide_plan(
                    state.mov_mat, m1, state.moving, panel1, state.seam_mu1,
                    support_table=state.table, rolling=False, guided=True,
                    contact_kd=kd1, smooth_patch=state.smooth_patch, edge_contact=state.edge_contact, preload_n=state.preload,
                    slider_material=state.slider_stock(),
                )
            state.power = state.power*(1.-fraction0)
        if state.split < state.n:
            lower = compile_two_body_slide_plan(
                state.mov_mat, state.mat_b, state.moving, state.b, state.obs.contact_mu, support_table=state.table,
                rolling=state.rolling, guided=state.guided, contact_kd=state.obs.contact_kd)
            upper_drive = np.arange(state.n) < state.split
            surfaces = ((state.slide, state.power*upper_drive), (lower, state.power*(~upper_drive)))
        else:
            surfaces = ((state.slide, state.power),)
        for surface_plan, work in surfaces:
            if apply_pw_share:
                work = work * surface_plan.plate_work_share
            if np.any(work > 0.):
                friction = self._principled_slide(state.obs, surface_plan, state.speed, work, state.seed, normal_share,
                                                  signed_speed=state.signed_speed)
                if state.is_seam_cross:
                    friction = unload_patch(friction, 1.-state.seam_before, surface_plan)
                state.audio += np.where(work > 0., friction, 0.) if state.rolling else friction
    if state.guided and state.rail.get("dims_m") and (state.rail_loaded or state.rail_events):
        state.mat = resolve_si_material(material_name(state.rail.get("material")) or "steel")
        state.dims = tuple(sorted(state.rail["dims_m"], reverse=True))
        geom = BodyGeometrySpec(state.mat.name, "flat_plate", state.mat.density_kg_m3*math.prod(state.dims), state.dims)
        if state.rail_events:
            strikes = compile_two_body_impact_plan(state.mov_mat, state.mat, state.moving, geom, state.rail_events)
            rail_audio, state._, state._, state.pulses, state.derivatives = self._principled_native(strikes, state.n, np.ones(state.n))
            self._radiate_contacts(rail_audio, strikes, state.pulses, state.derivatives, state.seed)
            state.audio += rail_audio
        if state.rail_loaded and np.any(state.rail_work):
            rp = compile_two_body_slide_plan(state.mov_mat, state.mat, state.moving, geom, state.rail_mu,
                contact_kd=state.params.get("contact_kd"), guided=True, smooth_patch=True, preload_n=state.preload,
                slider_material=state.slider_stock())
            state.audio += self._principled_slide(replace(state.obs, load_n_48k=state.obs.rail_load_n_48k), rp, state.speed,
                state.rail_work*rp.plate_work_share, state.seed, signed_speed=state.signed_speed)
    if state.guided and state.measured_power:
        credit = self._contact_credit(state.obs)
        state.audio = self._budget_pressure(state.audio, credit)
    meta = {"mechanism": state.obs.mechanism_kind, "primary_material": state.obs.primary_material,
            "secondary_material": state.obs.secondary_material, "slide_surface_material": state.surface.material,
            "events_count": len(state.plan.contacts)+len(state.rail_events)+len(state.landing_events), "resolved_geometry": state.resolved,
            "resolved_contact": state.plan.resolved_contact, "modes_hz_top5": state.plan.body_b.frequency_hz[:5].tolist(),
            "contact_kd": state.obs.contact_kd, "tau_c_s": [c.law.tau_c_s for c in state.plan.contacts]}
    if state.guided:
        meta["mechanism"] = f"planar_slide_{state.obs.slide_submode}"
    if "air_column" in state.plan.body_b.labels:
        column = state.plan.body_b.labels.index("air_column")
        meta["strike_zones"] = ["inner_floor" if g > 0 else "rim"
                                for g in state.plan.body_b.per_event_pickup_gains[:, column]]
    return (GLOBAL_MIC_GAIN*state.audio).astype(np.float32), meta
