"""Deformation branch: remaining soft families and finalize."""
from __future__ import annotations

import math
import numpy as np
from ...evidence.materials import material_name

from ..context import SceneFinished
from ..regex import SR
from ..dsp import _causal_hold_to_48k
from ...core.observation import DiscreteStrikeEvent


def _stage_soft_families(ctx):
    """Render tape, rope, paper and crease families."""
    if "hooks" in ctx.ch_mats_flat or "loops" in ctx.ch_mats_flat:
        ctx.events = ctx._meter_events("velcro_burst")
        ctx.intervals = ctx.surface.get("fastener_intervals_m")
        if ctx.intervals and "front_m" in ctx.s0_tr:
            ctx.front = np.asarray([state["front_m"] for state in ctx.st_tr])
            ctx.previous = np.r_[ctx.front[0],ctx.front[:-1]]
            ctx.engaged = sum(np.maximum(0., np.minimum(ctx.front,b)-np.maximum(ctx.previous,a))
                          for a,b in ctx.intervals)
            ctx.fraction = np.divide(ctx.engaged,ctx.front-ctx.previous,out=np.zeros_like(ctx.front),where=ctx.front>ctx.previous)
            ctx.pw_48k *= _causal_hold_to_48k(ctx.t_tr, ctx.fraction, ctx.n_samples)
        raise SceneFinished(ctx.soft_observation(
            mechanism_kind="soft_deform_fracture",
            soft_submode="velcro_rip",
            duration_s=ctx.duration_s,
            n_samples=ctx.n_samples,
            seed=ctx.seed,
            primary_material="velcro_hook_loop",
            secondary_material="fabric",
            power_w_48k=ctx.pw_48k,
            slip_speed_48k=ctx.soft_slip_48k,
            events=ctx.events,
            provenance_note=f"segmented_velcro_hook_rip_{len(ctx.events)}bursts",
        ))
    if "rope" in ctx.ch_mats_flat or "braid" in ctx.ch_mats_flat:
        ctx.events = ctx._meter_events("rope_snap")
        if ctx.has_traj and "broken" in ctx.s0_tr:
            ctx.br_arr = np.asarray([bool(x.get("broken", False)) for x in ctx.st_tr], dtype=bool)
            br_hits = np.flatnonzero(ctx.br_arr & np.r_[False, ~ctx.br_arr[:-1]])
            for ctx.idx_b in br_hits:
                ctx.tb = float(ctx.t_tr[ctx.idx_b])
                if 0.0 <= ctx.tb < ctx.duration_s and not any(0. <= ctx.tb - e.time_s < 0.05 for e in ctx.events):
                    ctx.ej = ctx.release_work(ctx.tb, 0.0)
                    ctx.events.append(DiscreteStrikeEvent(time_s=ctx.tb, energy_j=max(ctx.ej, 1.0e-4), event_role="rope_snap"))
            ctx.events.sort(key=lambda e: e.time_s)
        if ctx.events:
            k_sn = min(ctx.n_samples, max(0, int(math.ceil((ctx.events[0].time_s + 0.02) * SR))))
            ctx.pw_48k[k_sn:] = 0.0
        raise SceneFinished(ctx.soft_observation(
            mechanism_kind="soft_deform_fracture",
            soft_submode="rope_snap",
            duration_s=ctx.duration_s,
            n_samples=ctx.n_samples,
            seed=ctx.seed,
            primary_material="braided_rope",
            secondary_material="steel",
            power_w_48k=ctx.pw_48k,
            events=ctx.events,
            provenance_note="taut_rope_fiber_tensile_snap",
        ))
    if "cardboard" in ctx.ch_mats_flat:
        raise SceneFinished(ctx.soft_observation(
            mechanism_kind="soft_deform_fracture",
            soft_submode="cardboard_score",
            duration_s=ctx.duration_s,
            n_samples=ctx.n_samples,
            seed=ctx.seed,
            primary_material="cardboard",
            secondary_material="hardwood",
            power_w_48k=ctx.pw_48k,
            events=ctx._meter_events("paper_tear"),
            provenance_note="kraft_cardboard_score_fold",
        ))
    if "paper" in ctx.ch_mats_flat:
        tear_evs = ctx._meter_events("paper_tear")
        if ctx.has_traj and "crack_front_m" in ctx.s0_tr:
            cf = np.asarray([float(x.get("crack_front_m", 0.0)) for x in ctx.st_tr], dtype=np.float64)
            dcf = ctx._advancing(cf)
            act_cf = (dcf > 1.0e-7) & (~ctx.no_c)
            ctx.pw_48k *= _causal_hold_to_48k(ctx.t_tr, act_cf.astype(np.float64), ctx.n_samples)
            if np.any(act_cf):
                thr_cf = np.maximum(0.30 * np.maximum.accumulate(dcf), 1.0e-5)
                last_tc = -1.0
                for k_c in range(1, len(ctx.t_tr)):
                    tk_c = float(ctx.t_tr[k_c])
                    if 0.0 <= tk_c < ctx.duration_s and act_cf[k_c] and dcf[k_c] >= thr_cf[k_c] and dcf[k_c] >= dcf[k_c - 1] and (tk_c - last_tc) > 0.22:
                        if not any(0. <= tk_c - e.time_s < 0.12 for e in tear_evs):
                            ctx.stored = .5*ctx.release_work(tk_c, max(0.,last_tc))
                            if ctx.stored > 0.:
                                tear_evs.append(DiscreteStrikeEvent(tk_c, ctx.stored, event_role="paper_tear"))
                                last_tc = tk_c
                tear_evs.sort(key=lambda e: e.time_s)
                ctx.pw_48k *= .5
        raise SceneFinished(ctx.soft_observation(
            mechanism_kind="soft_deform_fracture",
            soft_submode="paper_tear",
            duration_s=ctx.duration_s,
            n_samples=ctx.n_samples,
            seed=ctx.seed,
            primary_material="paper",
            secondary_material="paper",
            power_w_48k=ctx.pw_48k,
            events=tear_evs,
            provenance_note=f"progressive_paper_tear_{len(tear_evs)}bursts",
        ))
    if "wood" in ctx.ch_mats_flat and ("opening" in ctx.s0_tr or "rib" in ctx.ch_mats_flat or "fan" in ctx.ch_mats_flat):
        fan_evs = ctx._meter_events("fan_rib")
        if ctx.has_traj and "opening" in ctx.s0_tr:
            op_arr = np.asarray([float(x.get("opening", 0.0)) for x in ctx.st_tr], dtype=np.float64)
            ctx.dop = np.abs(np.diff(op_arr, prepend=op_arr[0]))
            ctx.pw_48k = ctx.pw_48k * _causal_hold_to_48k(ctx.t_tr, ((ctx.dop > 1.0e-6) & (~ctx.no_c)).astype(np.float64), ctx.n_samples)
            last_rib = 0.
            for k_rib in range(1, 13):
                thr_r = k_rib / 12.0
                cr_r = np.flatnonzero((op_arr >= thr_r - 1.0e-6) & np.r_[False, op_arr[:-1] < thr_r - 1.0e-6] & (~ctx.no_c))
                for idx_r in cr_r:
                    tr_s = float(ctx.t_tr[idx_r])
                    if 0.0 <= tr_s < ctx.duration_s and not any(0. <= tr_s - e.time_s < 0.04 for e in fan_evs):
                        ctx.energy = ctx.release_work(tr_s, last_rib)*.18
                        if ctx.energy > 0.:
                            fan_evs.append(DiscreteStrikeEvent(tr_s, ctx.energy, event_role="fan_rib"))
                        last_rib = tr_s
            fan_evs.sort(key=lambda e: e.time_s)
        raise SceneFinished(ctx.soft_observation(
            mechanism_kind="soft_deform_fracture",
            soft_submode="wood_fan_snap",
            duration_s=ctx.duration_s,
            n_samples=ctx.n_samples,
            seed=ctx.seed,
            primary_material="hardwood",
            secondary_material="hardwood",
            power_w_48k=.82*ctx.pw_48k,
            events=fan_evs,
            provenance_note=f"wood_fan_rib_snaps_{len(fan_evs)}",
        ))


def _stage_deform_finalize(ctx):
    """Render the remaining deformation families."""
    if "thin shell" in ctx.ch_mats_flat or (ctx.has_traj and "compression" in ctx.s0_tr and "jaw_gap" in ctx.s0_tr):
        crinkle_evs = ctx._meter_events("polymer_buckle")
        if ctx.has_traj and "compression" in ctx.s0_tr:
            cp_arr = np.asarray([float(x.get("compression", 0.0)) for x in ctx.st_tr], dtype=np.float64)
            dcp = np.abs(np.diff(cp_arr, prepend=cp_arr[0]))
            ctx.pw_48k = ctx.pw_48k * _causal_hold_to_48k(ctx.t_tr, ((dcp > 1.0e-6) & (~ctx.no_c)).astype(np.float64), ctx.n_samples)
            cum_b = np.cumsum(np.where(~ctx.no_c, dcp, 0.0))
            buckle_strain = .11*ctx.surface.get("stock_scale", 1.)
            next_thr = buckle_strain
            last_buckle = 0.
            for k_b in range(len(ctx.t_tr)):
                tb_s = float(ctx.t_tr[k_b])
                if tb_s < 0.0 or tb_s >= ctx.duration_s:
                    continue
                while cum_b[k_b] >= next_thr:
                    if not any(0. <= tb_s - e.time_s < 0.03 for e in crinkle_evs):
                        ctx.stored = ctx.release_work(tb_s, last_buckle)*.18
                        if ctx.stored > 0.:
                            crinkle_evs.append(DiscreteStrikeEvent(tb_s, ctx.stored, event_role="polymer_buckle"))
                        last_buckle = tb_s
                    next_thr += buckle_strain
            crinkle_evs.sort(key=lambda e: e.time_s)
        raise SceneFinished(ctx.soft_observation(
            mechanism_kind="soft_deform_fracture",
            soft_submode="polymer_crinkle",
            duration_s=ctx.duration_s,
            n_samples=ctx.n_samples,
            seed=ctx.seed,
            primary_material="thin_polymer_shell",
            secondary_material="thin_polymer_shell",
            power_w_48k=.82*ctx.pw_48k,
            events=crinkle_evs,
            provenance_note=f"thin_polymer_shell_buckling_{len(crinkle_evs)}",
        ))
    if "open-cell" in ctx.ch_mats_flat:
        ctx.coord = next((k for k in ("pressure", "squeeze", "compression") if k in ctx.s0_tr), None)
        if ctx.coord:
            strain = np.array([state[ctx.coord] for state in ctx.st_tr])
            ctx.dt = np.maximum(np.diff(ctx.t_tr, prepend=ctx.t_tr[0]), 1./SR)
            rate = abs(np.diff(strain, prepend=strain[0])) / ctx.dt
            if ctx.coord == "squeeze" and "sphere_diameter_m" in ctx.surface and "pad_area_m2" in ctx.surface and "jaw_gap" in ctx.s0_tr:
                gap = np.array([state["jaw_gap"] for state in ctx.st_tr])
                # The gap just before load onset includes the finger
                # offsets. Each pad indents by half the subsequent closure.
                entering = (strain > 0) & (np.r_[0., strain[:-1]] <= 0)
                ctx.last = np.maximum.accumulate(np.where(entering, np.maximum(np.arange(len(gap))-1, 0), 0))
                ctx.diameter = ctx.surface["sphere_diameter_m"]
                ctx.depth = np.clip((gap[ctx.last]-gap)/2, 0., ctx.diameter/2)
                # dV/dh of a spherical cap is its current section area.
                ctx.area = np.minimum(ctx.surface["pad_area_m2"], math.pi*ctx.depth*(ctx.diameter-ctx.depth))
                rate *= ctx.area/ctx.surface["pad_area_m2"]
            ctx.soft_slip_48k = _causal_hold_to_48k(ctx.t_tr, rate, ctx.n_samples)
        raise SceneFinished(ctx.soft_observation(
            mechanism_kind="soft_deform_fracture",
            soft_submode="open_cell_foam",
            duration_s=ctx.duration_s,
            n_samples=ctx.n_samples,
            seed=ctx.seed,
            primary_material="open_cell_foam",
            secondary_material="hardwood",
            power_w_48k=ctx.pw_48k,
            flow_mod_48k=ctx.soft_slip_48k,
            provenance_note="quiet_viscoelastic_foam_compression",
        ))
    if "yarn" in ctx.ch_mats_flat:
        angular_speed = np.empty(0)
        if ctx.has_traj and all("rotation" in sample and "contact" in sample for sample in ctx.valid_traj):
            ctx.pos = np.asarray([sample["contact"] for sample in ctx.valid_traj])
            rot = np.asarray([sample["rotation"] for sample in ctx.valid_traj])
            ctx.dt = np.maximum(np.diff(ctx.t_tr, prepend=ctx.t_tr[0]), 1./SR)
            ctx.axial = np.linalg.norm(np.diff(ctx.pos, axis=0, prepend=ctx.pos[:1]), axis=1)/ctx.dt
            # Frobenius distance of successive rotation matrices = 2 sqrt(2) sin(theta/2).
            chord = np.linalg.norm(np.diff(rot, axis=0, prepend=rot[:1]), axis=(1,2))
            omega = 2*np.arcsin(np.minimum(1., chord/math.sqrt(8.)))/ctx.dt
            angular_speed = _causal_hold_to_48k(ctx.t_tr, omega, ctx.n_samples)
            ctx.radius = min(ctx.specimen_dims or (.04,))/2
            ctx.soft_slip_48k = _causal_hold_to_48k(ctx.t_tr, np.hypot(ctx.axial,ctx.radius*omega), ctx.n_samples)
        raise SceneFinished(ctx.soft_observation(
            mechanism_kind="soft_deform_fracture",
            soft_submode="yarn_creak",
            duration_s=ctx.duration_s,
            n_samples=ctx.n_samples,
            seed=ctx.seed,
            primary_material="braided_rope",
            secondary_material="fabric",
            power_w_48k=ctx.pw_48k,
            slip_speed_48k=ctx.soft_slip_48k,
            angular_speed_48k=angular_speed,
            events=ctx._meter_events("yarn_snap"),
            provenance_note="taut_yarn_fiber_micro_creak",
        ))
    if "fabric" in ctx.ch_mats_flat or "woven" in ctx.ch_mats_flat or "sheet_clamp_left" in ctx.scene_keys:
        ctx.f_sub = "fabric_drape" if "cylinder" in ctx.ch_mats_flat else ("fabric_fold" if "fold" in ctx.ch_mats_flat else "fabric_rub")
        evs_f = ctx._meter_events("strap_snap")
        if ctx.has_traj and "opening" in ctx.s0_tr:
            op = np.asarray([float(x.get("opening", 0.0)) for x in ctx.st_tr], dtype=np.float64)
            ctx.dop = np.where(~ctx.no_c, ctx._advancing(op), 0.0)
            last_s_t = -1.0
            for k_o in range(1, len(ctx.t_tr)):
                to = float(ctx.t_tr[k_o])
                if 0.0 <= to < ctx.duration_s and ctx.dop[k_o] > 0.010 and (to - last_s_t) > 0.25:
                    if not any(0. <= to - e.time_s < 0.08 for e in evs_f):
                        evs_f.append(DiscreteStrikeEvent(time_s=to, energy_j=0.0011, event_role="strap_snap"))
                        last_s_t = to
            evs_f.sort(key=lambda e: e.time_s)
        raise SceneFinished(ctx.soft_observation(
            mechanism_kind="soft_deform_fracture",
            soft_submode=ctx.f_sub,
            duration_s=ctx.duration_s,
            n_samples=ctx.n_samples,
            seed=ctx.seed,
            primary_material="fabric",
            secondary_material="fabric",
            power_w_48k=ctx.pw_48k,
            slip_speed_48k=ctx.soft_slip_48k,
            events=evs_f,
            provenance_note=f"woven_{ctx.f_sub}",
        ))
    is_dough = "dough" in ctx.ch_mats_flat or "roller" in ctx.ch_mats_flat or (ctx.has_traj and "rolled_front" in ctx.s0_tr)
    if is_dough:
        p_soft, s_soft, sub_soft = "dough_soft", "wood_medium", "dough_roll"
    else:
        p_cand = next((material_name(m) for _, ms in ctx.gen_chs for m in ms if material_name(m)), None)
        p_soft = p_cand or "dough_soft"
        s_soft = "wood_medium"
        sub_soft = "dough_roll"
    raise SceneFinished(ctx.soft_observation(
        mechanism_kind="soft_deform_fracture",
        soft_submode=sub_soft,
        duration_s=ctx.duration_s,
        n_samples=ctx.n_samples,
        seed=ctx.seed,
        primary_material=p_soft,
        secondary_material=s_soft,
        power_w_48k=ctx.pw_48k,
        events=ctx._meter_events("soft_impact"),
        provenance_note="viscoelastic_dough_roller_flatten" if is_dough else f"deform_{p_soft}",
    ))

