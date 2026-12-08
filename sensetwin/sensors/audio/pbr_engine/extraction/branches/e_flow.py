"""Granular branch: arrival variants and sub modes."""
from __future__ import annotations

import math
import numpy as np
from ...evidence.vessels import funnel_head
from ...material.si.catalog import resolve_si_material

from ..context import SceneFinished
from ..regex import SR
from ..dsp import _causal_hold_to_48k, _causal_one_pole_lp
from ...core.observation import DiscreteStrikeEvent


def _stage_arrival_variants(ctx):
    """Render the granular arrival variants."""
    if ctx.has_water_coupling:
        ev_times = [float(ctx.t_d[i]) for i in ctx.nz_ee]
        ev_ener = [float(ctx.ee_d[i]) for i in ctx.nz_ee]
        ev_pw = [float(ctx.pw_d[i]) for i in ctx.nz_ee]
        # Also include wet proxy arrivals when driver strikes are absent.
        if not ev_times and ctx.arr_obs:
            for ctx.rec in sorted(ctx.arr_obs, key=lambda x: float(x["time_s"])):
                ta = float(ctx.rec["time_s"])
                ea = float(ctx.rec.get("kinetic_arrival_j", 0.0) or 0.0)
                if 0.0 <= ta < ctx.duration_s and ea > 1.0e-8:
                    ev_times.append(ta)
                    ev_ener.append(ea)
                    ev_pw.append(max(ea * 30.0, 1.0e-4))
        ref_e = 3.0e-4  # Fixed physical reference energy (strictly causal: future strikes never alter earlier bubbles!).
        slap_events: list[DiscreteStrikeEvent] = []
        plunge_bubbles: list[tuple[float, float, float]] = []
        for ctx.idx_b, (ctx.tb, ctx.eb, pwb) in enumerate(zip(ev_times, ev_ener, ev_pw)):
            if pwb <= 1.0e-5:
                if ctx.eb > 1.0e-9:
                    slap_events.append(DiscreteStrikeEvent(time_s=ctx.tb, energy_j=ctx.eb, event_role="dry_chute_grain"))
                continue
            dt_prev = (ctx.tb - ev_times[ctx.idx_b - 1]) if ctx.idx_b > 0 else 1.0
            entrains_air = (ctx.eb >= 0.70 * ref_e) or (dt_prev < 0.085)
            w_bub = 0.58 if entrains_air else 0.0
            w_slap = 1.0 - w_bub
            slap_events.append(DiscreteStrikeEvent(time_s=ctx.tb, energy_j=ctx.eb * w_slap, event_role="water_slap"))
            if entrains_air and ctx.tb + 0.006 < ctx.duration_s:
                jit = 0.85 + 0.32 * (((ctx.idx_b * 37) % 11) / 10.0)
                r_bub = float(np.clip(0.0020 * ((max(ctx.eb, 1.0e-6) / ref_e) ** 0.28) * jit, 0.0011, 0.0036))
                amp_bub = float(np.clip(0.072 * math.sqrt((max(ctx.eb, 1.0e-5) * w_bub) / ref_e), 0.024, 0.115))
                plunge_bubbles.append((ctx.tb + 0.006, r_bub, amp_bub))
        plunge_bubbles.sort(key=lambda d: d[0])

        pw_plunge = _causal_one_pole_lp(ctx.held_pw_e, 0.048)
        if not np.any(pw_plunge > 1.0e-5) and any(e.event_role == "water_slap" for e in slap_events):
            # Synthesize causal hydrodynamic entry wake from wet arrival energy when driver power is silent.
            raw_wake = np.zeros(ctx.n_samples, dtype=np.float64)
            pkt_len = SR // 30
            for ctx.ev in slap_events:
                if ctx.ev.event_role == "water_slap":
                    s0 = int(math.floor(ctx.ev.time_s * SR))
                    s1 = min(ctx.n_samples, s0 + pkt_len)
                    if s1 > s0:
                        raw_wake[s0:s1] += ctx.ev.energy_j * float(SR) / float(pkt_len)
            pw_plunge = _causal_one_pole_lp(raw_wake, 0.048)
        ctx.submerged_mask = pw_plunge > 1.0e-5
        ctx.dp_dt = np.abs(np.diff(pw_plunge, prepend=0.0)) * SR
        ctx.flow_mod = np.clip(0.45 + 0.75 * _causal_one_pole_lp(np.clip(ctx.dp_dt / 0.30, 0.0, 1.5), 0.04), 0.0, 1.8)
        ctx.bub_rate_48k = np.where(ctx.submerged_mask, np.clip(42.0 * (pw_plunge / 0.08) ** 0.75, 0.0, 110.0), 0.0)
        p_mat_wp = ctx.resolved_particle_mat or "ceramic"
        raise SceneFinished(ctx.observation(
            mechanism_kind="granular_flow",
            granular_submode="water_plunge",
            duration_s=ctx.duration_s,
            n_samples=ctx.n_samples,
            seed=ctx.seed,
            primary_material=p_mat_wp,
            secondary_material="water_coffee",
            power_w_48k=pw_plunge,
            flow_mod_48k=ctx.flow_mod,
            bubble_rate_48k=ctx.bub_rate_48k,
            submerged_mask_48k=ctx.submerged_mask,
            events=slap_events,
            droplet_events=plunge_bubbles,
            provenance_note=f"beads_water_{len(slap_events)}evs_{len(plunge_bubbles)}bubbles",
        ))
    if "steel block" in ctx.ch_mats_flat or ("gravel" in ctx.ch_mats_flat and "block" in ctx.scene_keys):
        ctx.obs = ctx.observation(
            mechanism_kind="granular_flow", granular_submode="block_drop",
            duration_s=ctx.duration_s, n_samples=ctx.n_samples, seed=ctx.seed,
            primary_material=ctx.resolved_particle_mat or "mineral_stone", secondary_material="steel",
            power_w_48k=ctx.pw_48k, provenance_note="solid_block_into_gravel_bed",
        )
        grain = resolve_si_material(ctx.obs.primary_material)
        ctx.radius = ctx.obs.grain_radius_m or grain.grain_radius_m
        mass = ctx.obs.grain_mass_kg or 4.0 * math.pi * grain.density_kg_m3 * (ctx.radius ** 3) / 3.0
        footprint = math.prod(ctx.obs.specimen_dims_m[:2]) if ctx.obs.specimen_dims_m else (
            ctx.obs.mass_kg / resolve_si_material(ctx.obs.source_body_material or "steel").density_kg_m3
        ) ** (2.0 / 3.0)
        count = max(1, round(footprint / (2.0 * math.sqrt(3.0) * (ctx.radius ** 2))))
        rng = np.random.default_rng(ctx.seed)
        for ctx.index in ctx.nz_ee:
            ctx.time = float(ctx.t_d[ctx.index])
            ctx.work = float(ctx.ee_d[ctx.index])
            weights = rng.dirichlet(np.ones(count))
            flight = 2.0 * math.sqrt(2.0 * ctx.work / (mass * count)) / 9.81
            delays = np.r_[0.0, np.sort(rng.uniform(0.0, flight, count - 1))]
            for delay, weight in zip(delays, weights):
                if ctx.time + delay < ctx.duration_s:
                    ctx.obs.events.append(DiscreteStrikeEvent(ctx.time + delay, ctx.work * weight, event_role="grain"))
        raise SceneFinished(ctx._apply_arrival_budget(ctx.obs))
    if "impact" in ctx.ch_kinds:
        ctx.events = []
        seen_active_pour = False
        for ctx.idx_e in ctx.nz_ee:
            ctx.te = float(ctx.t_d[ctx.idx_e])
            ctx.eb = float(ctx.ee_d[ctx.idx_e])
            pw_local = float(ctx.pw_d[ctx.idx_e])
            if pw_local >= 0.05:
                seen_active_pour = True
            # Causal duration-independent set-down criterion: quiet post-pour container strike.
            is_setdown = seen_active_pour and (pw_local < 0.05) and (ctx.eb < 0.02)
            ctx.events.append(DiscreteStrikeEvent(time_s=ctx.te, energy_j=ctx.eb, event_role="set_down" if is_setdown else "grain"))
        raise SceneFinished(ctx._apply_arrival_budget(ctx.observation(
            mechanism_kind="granular_flow",
            granular_submode="shake_pour",
            duration_s=ctx.duration_s,
            n_samples=ctx.n_samples,
            seed=ctx.seed,
            primary_material=ctx.resolved_particle_mat or "seed_grain",
            secondary_material="ceramic",
            power_w_48k=ctx.pw_48k,
            events=ctx.events,
            provenance_note=f"dispersed_seed_pour_{len(ctx.events)}grains",
        )))
    if "cup wall" in ctx.ch_mats_flat or "chickpea" in ctx.ch_mats_flat:
        rng = np.random.default_rng(ctx.seed + 505)
        ctx.events = []
        for ctx.idx_e in ctx.nz_ee:
            ctx.te = float(ctx.t_d[ctx.idx_e])
            ctx.eb = float(ctx.ee_d[ctx.idx_e])
            for ctx.off in (0.0, float(rng.uniform(0.012, 0.035))):
                if ctx.te + ctx.off < ctx.duration_s:
                    ctx.events.append(DiscreteStrikeEvent(time_s=ctx.te + ctx.off, energy_j=ctx.eb / 2.0, event_role="grain"))
        raise SceneFinished(ctx._apply_arrival_budget(ctx.observation(
            mechanism_kind="granular_flow",
            granular_submode="cup_shake",
            duration_s=ctx.duration_s,
            n_samples=ctx.n_samples,
            seed=ctx.seed,
            primary_material=ctx.resolved_particle_mat or "bean_grain",
            secondary_material="ceramic",
            power_w_48k=ctx.pw_48k,
            events=ctx.events,
            provenance_note="enclosed_cup_grain_shake",
        )))


def _stage_granular_submodes(ctx):
    """Render the remaining granular sub modes."""
    if "tray" in ctx.ch_mats_flat or "bead" in ctx.ch_mats_flat:
        ctx.events = [DiscreteStrikeEvent(time_s=float(ctx.t_d[i]), energy_j=float(ctx.ee_d[i]), event_role="grain") for i in ctx.nz_ee]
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
        ctx.events = [DiscreteStrikeEvent(time_s=float(ctx.t_d[i]), energy_j=float(ctx.ee_d[i]), event_role="grain") for i in ctx.nz_ee]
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
        ctx.events = [DiscreteStrikeEvent(time_s=float(ctx.t_d[i]), energy_j=float(ctx.ee_d[i]), event_role="grain") for i in ctx.nz_ee]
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


def _stage_granular_finalize(ctx):
    """Render the granular bed observation."""
    rate_d = np.zeros_like(ctx.t_d)
    cur_r = 0.0
    ctx.events = []
    for ctx.k in range(len(ctx.t_d)):
        ctx.tk = float(ctx.t_d[ctx.k])
        ctx.dt_k = float(ctx.t_d[ctx.k] - ctx.t_d[ctx.k - 1]) if ctx.k > 0 and float(ctx.t_d[ctx.k] - ctx.t_d[ctx.k - 1]) > 0.0 else (1.0 / 30.0)
        decay_r = math.exp(-ctx.dt_k / 0.18)
        has_ev = 1.0 if ctx.ee_d[ctx.k] > 1.0e-8 else 0.0
        cur_r = cur_r * decay_r + (has_ev / 0.18) * (1.0 - decay_r) * (0.18 / max(ctx.dt_k, 1.0e-4))
        rate_d[ctx.k] = cur_r
        if ctx.ee_d[ctx.k] > 1.0e-8 and 0.0 <= ctx.tk < ctx.duration_s:
            ctx.events.append(DiscreteStrikeEvent(time_s=ctx.tk, energy_j=float(ctx.ee_d[ctx.k]), event_role="grain"))
    rate_48k = _causal_one_pole_lp(_causal_hold_to_48k(ctx.t_d, rate_d, ctx.n_samples), 0.025)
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
        provenance_note=f"dense_pile_shear_vs_sparse_impacts_{len(ctx.events)}evs",
    )))

