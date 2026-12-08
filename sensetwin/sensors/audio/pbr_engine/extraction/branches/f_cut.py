"""Deformation branch: brittle and soft fracture families."""
from __future__ import annotations

import math
import numpy as np
from ...evidence.deformation import cutting_contact
from ...material.si.catalog import resolve_si_material

from ..context import SceneFinished
from ..regex import SR
from ..dsp import _causal_hold_to_48k
from ...core.observation import DiscreteStrikeEvent


def _stage_brittle_families(ctx):
    """Render brittle and timber fracture families."""
    if ("ceramic" in ctx.ch_mats_flat and "press" in ctx.ch_mats_flat) or ("fracture" in ctx.s0_tr):
        if ctx.has_traj and "fracture" in ctx.s0_tr:
            # Build chronological queue of metered packets and damage-threshold crossings,
            # reconciling ONLY against already-emitted events and releasing strictly from the
            # contact-gated elastic strain work reservoir (no future lookahead, no 10 uJ floor on zero work!).
            dmg = np.asarray([float(x.get("fracture", 0.0)) for x in ctx.st_tr], dtype=np.float64)
            candidates: list[tuple[float, int, float]] = []  # (time_s, kind: 0=meter, 1=dmg, meter_j)
            for ctx.i in ctx.nz_ee:
                ctx.tm = float(ctx.t_d[ctx.i])
                if 0.0 <= ctx.tm < ctx.duration_s:
                    candidates.append((ctx.tm, 0, float(ctx.ee_d[ctx.i])))
            for thr_f in (0.5, 1.0):
                cr = np.flatnonzero((dmg >= thr_f) & np.r_[False, dmg[:-1] < thr_f] & (~ctx.no_c))
                for idx_c in cr:
                    tc = float(ctx.t_tr[idx_c])
                    if 0.0 <= tc < ctx.duration_s:
                        candidates.append((tc, 1, 0.0))
            candidates.sort(key=lambda item: (item[0], item[1]))
            ctx.events = []
            reservoir_j = 0.0
            last_t = 0.0
            for tc, kind_c, meter_j in candidates:
                if tc > last_t:
                    reservoir_j += ctx.release_work(tc, last_t)
                    last_t = tc
                if kind_c == 0:
                    if meter_j > 0.0:
                        ctx.events.append(DiscreteStrikeEvent(time_s=tc, energy_j=meter_j, event_role="shard_crack"))
                        reservoir_j = max(0.0, reservoir_j - meter_j)
                else:
                    # Reconcile strictly against ALREADY-emitted events (e.time_s <= tc).
                    if not any(0.0 <= (tc - e.time_s) < 0.05 for e in ctx.events):
                        if reservoir_j > 1.0e-12:
                            ctx.events.append(DiscreteStrikeEvent(time_s=tc, energy_j=reservoir_j, event_role="shard_crack"))
                            reservoir_j = 0.0
            # Brittle ceramic press strain work is stored elastically and released causally
            # at damage fracture thresholds; never double-count it as continuous rubbing hiss.
            ctx.pw_48k = np.zeros(ctx.n_samples, dtype=np.float64)
        else:
            ctx.events = ctx._meter_events("shard_crack")
        raise SceneFinished(ctx.soft_observation(
            mechanism_kind="soft_deform_fracture",
            soft_submode="porcelain_crush",
            duration_s=ctx.duration_s,
            n_samples=ctx.n_samples,
            seed=ctx.seed,
            primary_material="porcelain",
            secondary_material="hardwood",
            power_w_48k=ctx.pw_48k,
            events=ctx.events,
            provenance_note=f"brittle_porcelain_crush_{len(ctx.events)}cracks",
        ))
    if "wedge" in ctx.ch_mats_flat and "wood" in ctx.ch_mats_flat:
        ctx.events = ctx._meter_events("wood_cleave")
        if ctx.has_traj and "split_angle_rad" in ctx.s0_tr:
            ang = np.asarray([float(x.get("split_angle_rad", 0.0)) for x in ctx.st_tr], dtype=np.float64)
            dang = ctx._advancing(ang)
            act_ang = (dang > 1.0e-7) & (~ctx.no_c)
            ctx.pw_48k *= _causal_hold_to_48k(ctx.t_tr, act_ang.astype(np.float64), ctx.n_samples)
            # As the split opens, the transverse span swept by the
            # crack front advances through groups of bridging wood fibres.
            wood = resolve_si_material("hardwood")
            fragment = ctx.surface.get("fragment_dims_m") or ctx.specimen_dims or (.034,.078,.119)
            length = max(fragment)
            spacing = math.pi*math.sqrt(2*length*wood.surface_roughness_m*ctx.surface["texture_scale"])
            ctx.front = length*np.sin(np.clip(ang, 0., math.pi/2))
            bundles = np.floor(np.maximum.accumulate(ctx.front)/spacing)
            crossings = np.flatnonzero(np.diff(bundles, prepend=bundles[0]) > 0)
            ctx.previous = 0.
            for ctx.index in crossings:
                ctx.stamp = float(ctx.t_tr[ctx.index])
                if not act_ang[ctx.index] or ctx.stamp >= ctx.duration_s:
                    continue
                ctx.stored = ctx.release_work(ctx.stamp, ctx.previous)/2
                metered = sum(e.energy_j for e in ctx.events if ctx.previous < e.time_s <= ctx.stamp)
                if ctx.stored > metered:
                    ctx.events.append(DiscreteStrikeEvent(ctx.stamp, ctx.stored-metered, event_role="wood_cleave"))
                ctx.previous = ctx.stamp
            ctx.pw_48k *= 0.5
            ctx.events.sort(key=lambda e: e.time_s)
        raise SceneFinished(ctx.soft_observation(
            mechanism_kind="soft_deform_fracture",
            soft_submode="wood_cleave",
            duration_s=ctx.duration_s,
            n_samples=ctx.n_samples,
            seed=ctx.seed,
            primary_material="hardwood",
            secondary_material="wood_medium",
            power_w_48k=ctx.pw_48k,
            events=ctx.events,
            provenance_note="wedge_wood_fiber_cleave",
        ))
    if "cell interior" in ctx.ch_mats_flat:
        tap_evs = ctx._meter_events("board_tap")
        if ctx.has_traj and "cut1" in ctx.s0_tr:
            cutting = np.zeros(len(ctx.t_tr), dtype=bool)
            # A generic meter packet can mark cell rupture before touchdown.
            # Only a completed descending stroke delivers work to the board.
            ctx.meter = tap_evs
            tap_evs = []
            for section, ctx.coord in enumerate(("cut1", "cut2")):
                progress = np.array([state.get(ctx.coord, 0.) for state in ctx.st_tr])
                inside, done = cutting_contact(progress, ctx.valid_traj, ctx.no_cut_tr | ctx.no_c, ctx.surface, ctx.setup, section)
                cutting |= inside & ~done
                for idx in np.flatnonzero(done):
                    tt = float(ctx.t_tr[idx])
                    if tt < ctx.duration_s:
                        ctx.energy = sum(e.energy_j for e in ctx.meter if abs(e.time_s-tt) < .5/SR)
                        # Work delivered during the final in-flesh descent.
                        ctx.engaged = np.flatnonzero(inside[:idx])
                        ctx.start = ctx.t_tr[ctx.engaged[0]] if len(ctx.engaged) else ctx.t_tr[max(0,idx-1)]
                        ctx.energy += ctx.release_work(tt, ctx.start) * .04
                        tap_evs.append(DiscreteStrikeEvent(tt, ctx.energy, event_role="board_tap"))
            ctx.pw_48k *= _causal_hold_to_48k(ctx.t_tr, cutting.astype(float), ctx.n_samples)
        raise SceneFinished(ctx.soft_observation(
            mechanism_kind="soft_deform_fracture",
            soft_submode="crisp_fruit_slice",
            duration_s=ctx.duration_s,
            n_samples=ctx.n_samples,
            seed=ctx.seed,
            primary_material="crisp_produce",
            secondary_material="hardwood",
            support_length_m=ctx.support_length_m,
            power_w_48k=ctx.pw_48k,
            events=tap_evs,
            provenance_note="crisp_cellular_produce_slice",
        ))
    if ("knife" in ctx.scene_keys and "board" in ctx.scene_keys) or ("soft fruit" in ctx.ch_mats_flat):
        tap_evs = ctx._meter_events("board_tap")
        if ctx.has_traj and "cut" in ctx.s0_tr and "sweep" in ctx.s0_tr:
            ct_arr = np.asarray([float(x.get("cut", 0.0)) for x in ctx.st_tr], dtype=np.float64)
            sw_arr = np.asarray([float(x.get("sweep", 0.0)) for x in ctx.st_tr], dtype=np.float64)
            lf_arr = np.asarray([float(x.get("lift", 0.0)) for x in ctx.st_tr], dtype=np.float64)
            no_cut_c = np.asarray([bool(x.get("no_contact", False)) or bool(x.get("no_cut", False)) for x in ctx.st_tr], dtype=bool)
            no_sw = np.asarray([bool(x.get("no_sweep_contact", False)) or bool(x.get("no_contact", False)) for x in ctx.st_tr], dtype=bool)
            cut_act, touched = cutting_contact(ct_arr, ctx.valid_traj, no_cut_c, ctx.surface, ctx.setup, 0)
            sw_act = (np.abs(np.diff(sw_arr, prepend=sw_arr[0])) > 1.0e-6) & (lf_arr <= 1.0e-5) & (~no_sw)
            cut_m = _causal_hold_to_48k(ctx.t_tr, cut_act.astype(np.float64), ctx.n_samples) > 0.5
            sw_m = _causal_hold_to_48k(ctx.t_tr, sw_act.astype(np.float64), ctx.n_samples) > 0.5
            both_m = cut_m & sw_m
            slice_pw = ctx.pw_48k * np.where(both_m, 0.5, cut_m.astype(np.float64))
            sweep_pw = ctx.pw_48k * np.where(both_m, 0.5, sw_m.astype(np.float64))
            done_ct = np.flatnonzero(touched)
            for idx_t in done_ct:
                tt = float(ctx.t_tr[idx_t])
                if 0.0 <= tt < ctx.duration_s and not any(0. <= tt - e.time_s < 0.08 for e in tap_evs):
                    tap_evs.append(DiscreteStrikeEvent(time_s=tt, energy_j=ctx.release_work(tt, ctx.t_tr[max(0, idx_t - 1)]), event_role="board_tap"))
            tap_evs.sort(key=lambda e: e.time_s)
            t_tap = tap_evs[0].time_s if tap_evs else ctx.duration_s
        else:
            t_tap = tap_evs[0].time_s if tap_evs else ctx.duration_s
            k_tap = min(ctx.n_samples, max(0, int(math.ceil(t_tap * SR))))
            slice_pw = ctx.pw_48k.copy()
            sweep_pw = ctx.pw_48k.copy()
            slice_pw[k_tap:] = 0.0
            sweep_pw[:k_tap] = 0.0
        raise SceneFinished(ctx.soft_observation(
            mechanism_kind="soft_deform_fracture",
            soft_submode="slice_board_sweep",
            duration_s=ctx.duration_s,
            n_samples=ctx.n_samples,
            seed=ctx.seed,
            primary_material="dough_soft",
            secondary_material="hardwood",
            support_length_m=ctx.support_length_m,
            power_w_48k=slice_pw,
            aux_power_w_48k=sweep_pw,
            events=tap_evs,
            provenance_note=f"fruit_slice_wood_board_tap@{t_tap:.2f}s_sweep",
        ))
    if "adhesive" in ctx.ch_mats_flat:
        peel_evs = ctx._meter_events("peel_burst")
        if ctx.has_traj and "separated_patches" in ctx.s0_tr:
            sp_arr = np.asarray([float(x.get("separated_patches", 0.0) or 0.0) for x in ctx.st_tr], dtype=np.float64)
            dsp = ctx._advancing(sp_arr)
            for idx_p in np.flatnonzero((dsp > 0.5) & (~ctx.no_c)):
                tp = float(ctx.t_tr[idx_p])
                if 0.0 <= tp < ctx.duration_s and not any(0. <= tp - e.time_s < 0.02 for e in peel_evs):
                    peel_evs.append(DiscreteStrikeEvent(time_s=tp, energy_j=max(ctx.release_work(tp, ctx.t_tr[max(0, idx_p - 1)]), 1.0e-5), event_role="peel_burst"))
            peel_evs.sort(key=lambda e: e.time_s)
        raise SceneFinished(ctx.soft_observation(
            mechanism_kind="soft_deform_fracture",
            soft_submode="adhesive_peel",
            duration_s=ctx.duration_s,
            n_samples=ctx.n_samples,
            seed=ctx.seed,
            primary_material="adhesive_tape",
            secondary_material="cardboard",
            power_w_48k=ctx.pw_48k,
            slip_speed_48k=ctx.soft_slip_48k,
            events=peel_evs,
            provenance_note="psa_adhesive_cavitation_peel",
        ))

