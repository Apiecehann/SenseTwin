"""Granular arrival branch: arrival variants and sub modes."""
from __future__ import annotations

import math
import numpy as np
from ....evidence.vessels import funnel_head
from ....material.si.catalog import resolve_si_material

from ...context import SceneFinished
from ...regex import SR
from ...dsp import _causal_hold_to_48k, _causal_one_pole_lp
from ....core.observation import DiscreteStrikeEvent
from .water import _finish_water_plunge


def _stage_arrival_variants(ctx):
    """Render the granular arrival variants."""
    if ctx.has_water_coupling:
        _finish_water_plunge(ctx)
    block_into_gravel = ("gravel" in ctx.ch_mats_flat
                         and "block" in ctx.scene_keys)
    if "steel block" in ctx.ch_mats_flat or block_into_gravel:
        _finish_block_drop(ctx)
    if "impact" in ctx.ch_kinds:
        _finish_shake_pour(ctx)
    if "cup wall" in ctx.ch_mats_flat or "chickpea" in ctx.ch_mats_flat:
        _finish_cup_shake(ctx)


def _finish_block_drop(ctx):
    """Emit the solid block into a gravel bed variant."""
    ctx.obs = ctx.observation(
        mechanism_kind="granular_flow", granular_submode="block_drop",
        duration_s=ctx.duration_s, n_samples=ctx.n_samples, seed=ctx.seed,
        primary_material=ctx.resolved_particle_mat or "mineral_stone",
        secondary_material="steel",
        power_w_48k=ctx.pw_48k, provenance_note="solid_block_into_gravel_bed",
    )
    grain = resolve_si_material(ctx.obs.primary_material)
    ctx.radius = ctx.obs.grain_radius_m or grain.grain_radius_m
    mass = ctx.obs.grain_mass_kg
    if not mass:
        mass = 4.0 * math.pi * grain.density_kg_m3 * (ctx.radius ** 3) / 3.0
    footprint = _block_footprint(ctx)
    grain_area = 2.0 * math.sqrt(3.0) * (ctx.radius ** 2)
    count = max(1, round(footprint / grain_area))
    rng = np.random.default_rng(ctx.seed)
    for idx in ctx.nz_ee:
        strike_time = float(ctx.t_d[idx])
        strike_work = float(ctx.ee_d[idx])
        _scatter_block_strikes(ctx, rng, mass, count, strike_time, strike_work)
    raise SceneFinished(ctx._apply_arrival_budget(ctx.obs))


def _block_footprint(ctx):
    """Estimate the bed contact footprint of the falling block."""
    if ctx.obs.specimen_dims_m:
        return math.prod(ctx.obs.specimen_dims_m[:2])
    body = resolve_si_material(ctx.obs.source_body_material or "steel")
    volume = ctx.obs.mass_kg / body.density_kg_m3
    return volume ** (2.0 / 3.0)


def _scatter_block_strikes(ctx, rng, mass, count, time_s, work_j):
    """Scatter one block impact into weighted grain strikes."""
    weights = rng.dirichlet(np.ones(count))
    flight = 2.0 * math.sqrt(2.0 * work_j / (mass * count)) / 9.81
    delays = np.r_[0.0, np.sort(rng.uniform(0.0, flight, count - 1))]
    for delay, weight in zip(delays, weights):
        if time_s + delay < ctx.duration_s:
            ctx.obs.events.append(DiscreteStrikeEvent(
                time_s + delay, work_j * weight, event_role="grain"))


def _finish_shake_pour(ctx):
    """Emit the dispersed shake-and-pour variant."""
    events = []
    seen_active_pour = False
    for idx_e in ctx.nz_ee:
        te = float(ctx.t_d[idx_e])
        eb = float(ctx.ee_d[idx_e])
        pw_local = float(ctx.pw_d[idx_e])
        if pw_local >= 0.05:
            seen_active_pour = True
        # Causal quiet post-pour container strike.
        is_setdown = seen_active_pour and pw_local < 0.05 and eb < 0.02
        role = "set_down" if is_setdown else "grain"
        events.append(DiscreteStrikeEvent(
            time_s=te, energy_j=eb, event_role=role))
    raise SceneFinished(ctx._apply_arrival_budget(ctx.observation(
        mechanism_kind="granular_flow",
        granular_submode="shake_pour",
        duration_s=ctx.duration_s,
        n_samples=ctx.n_samples,
        seed=ctx.seed,
        primary_material=ctx.resolved_particle_mat or "seed_grain",
        secondary_material="ceramic",
        power_w_48k=ctx.pw_48k,
        events=events,
        provenance_note=f"dispersed_seed_pour_{len(events)}grains",
    )))


def _finish_cup_shake(ctx):
    """Emit the enclosed cup grain-shake variant."""
    rng = np.random.default_rng(ctx.seed + 505)
    events = []
    for idx_e in ctx.nz_ee:
        te = float(ctx.t_d[idx_e])
        eb = float(ctx.ee_d[idx_e])
        for off in (0.0, float(rng.uniform(0.012, 0.035))):
            if te + off < ctx.duration_s:
                events.append(DiscreteStrikeEvent(
                    time_s=te + off, energy_j=eb / 2.0, event_role="grain"))
    raise SceneFinished(ctx._apply_arrival_budget(ctx.observation(
        mechanism_kind="granular_flow",
        granular_submode="cup_shake",
        duration_s=ctx.duration_s,
        n_samples=ctx.n_samples,
        seed=ctx.seed,
        primary_material=ctx.resolved_particle_mat or "bean_grain",
        secondary_material="ceramic",
        power_w_48k=ctx.pw_48k,
        events=events,
        provenance_note="enclosed_cup_grain_shake",
    )))


def _stage_granular_submodes(ctx):
    """Render the remaining granular sub modes."""
    if "tray" in ctx.ch_mats_flat or "bead" in ctx.ch_mats_flat:
        ctx.events = _grain_events(ctx)
        if ctx.sim_bed_count == 0:
            raise SceneFinished(ctx._apply_arrival_budget(ctx.observation(
                mechanism_kind="granular_flow",
                granular_submode="bead_dry_bowl",
                duration_s=ctx.duration_s,
                n_samples=ctx.n_samples,
                seed=ctx.seed,
                primary_material=ctx.resolved_particle_mat or "ceramic",
                secondary_material="ceramic",
                power_w_48k=ctx.pw_48k,
                events=ctx.events,
                provenance_note=f"beads_dry_bowl_{len(ctx.events)}impacts",
            )))
        raise SceneFinished(ctx._apply_arrival_budget(ctx.observation(
            mechanism_kind="granular_flow",
            granular_submode="tray_roll",
            duration_s=ctx.duration_s,
            n_samples=ctx.n_samples,
            seed=ctx.seed,
            primary_material=ctx.resolved_particle_mat or "ceramic",
            secondary_material="hardwood",
            power_w_48k=ctx.pw_48k,
            events=ctx.events,
            provenance_note="shallow_tray_bead_roll",
        )))
    if "stone" in ctx.ch_mats_flat:
        ctx.events = _grain_events(ctx)
        raise SceneFinished(ctx._apply_arrival_budget(ctx.observation(
            mechanism_kind="granular_flow",
            granular_submode="mineral_pour",
            duration_s=ctx.duration_s,
            n_samples=ctx.n_samples,
            seed=ctx.seed,
            primary_material=ctx.resolved_particle_mat or "mineral_stone",
            secondary_material="mineral_stone",
            power_w_48k=ctx.pw_48k,
            events=ctx.events,
            provenance_note=f"mineral_stone_flow_{len(ctx.events)}impacts",
        )))
    if funnel_head(ctx.bodies) is not None:
        ctx.events = _grain_events(ctx)
        raise SceneFinished(ctx._apply_arrival_budget(ctx.observation(
            mechanism_kind="granular_flow",
            granular_submode="fine_funnel",
            duration_s=ctx.duration_s,
            n_samples=ctx.n_samples,
            seed=ctx.seed,
            primary_material=ctx.resolved_particle_mat or "fine_grain",
            secondary_material="rigid_chute",
            power_w_48k=ctx.pw_48k,
            events=ctx.events,
            provenance_note="fine_grain_funnel_trickle",
        )))


def _grain_events(ctx):
    """Build one grain strike per in-window drive event."""
    events = []
    for idx in ctx.nz_ee:
        events.append(DiscreteStrikeEvent(
            time_s=float(ctx.t_d[idx]),
            energy_j=float(ctx.ee_d[idx]),
            event_role="grain"))
    return events


def _sample_dt(ctx, k):
    """Return a positive sample interval for the rate accumulator."""
    if k <= 0:
        return 1.0 / 30.0
    delta = float(ctx.t_d[k] - ctx.t_d[k - 1])
    return delta if delta > 0.0 else 1.0 / 30.0


def _stage_granular_finalize(ctx):
    """Render the granular bed observation."""
    rate_d = np.zeros_like(ctx.t_d)
    cur_r = 0.0
    ctx.events = []
    for ctx.k in range(len(ctx.t_d)):
        ctx.tk = float(ctx.t_d[ctx.k])
        ctx.dt_k = _sample_dt(ctx, ctx.k)
        decay_r = math.exp(-ctx.dt_k / 0.18)
        has_ev = 1.0 if ctx.ee_d[ctx.k] > 1.0e-8 else 0.0
        weight = (1.0 - decay_r) * (0.18 / max(ctx.dt_k, 1.0e-4))
        cur_r = cur_r * decay_r + (has_ev / 0.18) * weight
        rate_d[ctx.k] = cur_r
        if ctx.ee_d[ctx.k] > 1.0e-8 and 0.0 <= ctx.tk < ctx.duration_s:
            energy = float(ctx.ee_d[ctx.k])
            ctx.events.append(DiscreteStrikeEvent(
                time_s=ctx.tk, energy_j=energy, event_role="grain"))
    held_rate = _causal_hold_to_48k(ctx.t_d, rate_d, ctx.n_samples)
    rate_48k = _causal_one_pole_lp(held_rate, 0.025)
    raise SceneFinished(ctx._apply_arrival_budget(ctx.observation(
        mechanism_kind="granular_flow",
        granular_submode="scoop",
        duration_s=ctx.duration_s,
        n_samples=ctx.n_samples,
        seed=ctx.seed,
        primary_material=ctx.resolved_particle_mat or "bean_grain",
        secondary_material="hardwood",
        power_w_48k=ctx.pw_48k,
        grain_rate_hz_48k=rate_48k,
        events=ctx.events,
        provenance_note=(
            f"dense_pile_shear_vs_sparse_impacts_{len(ctx.events)}evs"),
    )))
