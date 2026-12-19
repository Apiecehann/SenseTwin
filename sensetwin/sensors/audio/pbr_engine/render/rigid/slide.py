"""Rigid contact stages: slide fields and slide rendering."""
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
from ..listener import active_listener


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


def _slider_stock(obs, smooth_patch, moving_material):
    """Keep the lazy material lookup free of a cycle through contact state."""
    def resolve():
        if smooth_patch and obs.source_body_material:
            stock = material_name(obs.source_body_material)
            if stock:
                return resolve_si_material(stock)
        return moving_material

    return resolve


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
    state.slider_stock = _slider_stock(
        state.obs, state.smooth_patch, state.mov_mat)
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


def surface_work(work, plan, apply_share):
    return work * plan.plate_work_share if apply_share else work


def surface_pressure(state, work, friction):
    """Keep delayed arrivals from a metered rolling source."""
    spatial = active_listener.get() is not None
    delayed = state.measured_power and spatial
    if state.rolling and not delayed:
        return np.where(work > 0., friction, 0.)
    return friction
