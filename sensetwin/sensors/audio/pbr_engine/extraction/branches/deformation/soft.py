"""Deformation branch: velcro, rope, cardboard, paper and wood fan."""
from __future__ import annotations

import math

import numpy as np

from ....core.observation import DiscreteStrikeEvent
from ...context import SceneFinished
from ...dsp import _causal_hold_to_48k
from ...regex import SR


def _velcro_fraction(ctx):
    """Charge the rip power by the engaged fraction of each interval."""
    ctx.front = np.asarray([state["front_m"] for state in ctx.st_tr])
    ctx.previous = np.r_[ctx.front[0], ctx.front[:-1]]
    ctx.engaged = sum(
        np.maximum(0.0, np.minimum(ctx.front, b) - np.maximum(ctx.previous, a))
        for a, b in ctx.intervals
    )
    ctx.fraction = np.divide(
        ctx.engaged,
        ctx.front - ctx.previous,
        out=np.zeros_like(ctx.front),
        where=ctx.front > ctx.previous,
    )
    ctx.pw_48k *= _causal_hold_to_48k(ctx.t_tr, ctx.fraction, ctx.n_samples)


def _stage_velcro(ctx):
    """Segmented hook-and-loop rip."""
    ctx.events = ctx._meter_events("velcro_burst")
    ctx.intervals = ctx.surface.get("fastener_intervals_m")
    if ctx.intervals and "front_m" in ctx.s0_tr:
        _velcro_fraction(ctx)
    bursts = len(ctx.events)
    raise SceneFinished(
        ctx.soft_observation(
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
            provenance_note=f"segmented_velcro_hook_rip_{bursts}bursts",
        )
    )


def _rope_breaks(ctx):
    """Append a snap at every rising edge of the broken flag."""
    ctx.br_arr = np.asarray(
        [bool(x.get("broken", False)) for x in ctx.st_tr],
        dtype=bool,
    )
    rising = ctx.br_arr & np.r_[False, ~ctx.br_arr[:-1]]
    for ctx.idx_b in np.flatnonzero(rising):
        ctx.tb = float(ctx.t_tr[ctx.idx_b])
        if not (0.0 <= ctx.tb < ctx.duration_s):
            continue
        if any(0.0 <= ctx.tb - e.time_s < 0.05 for e in ctx.events):
            continue
        ctx.ej = ctx.release_work(ctx.tb, 0.0)
        ctx.events.append(
            DiscreteStrikeEvent(
                time_s=ctx.tb,
                energy_j=max(ctx.ej, 1.0e-4),
                event_role="rope_snap",
            )
        )
    ctx.events.sort(key=lambda e: e.time_s)


def _stage_rope(ctx):
    """Taut rope fiber tensile snap."""
    ctx.events = ctx._meter_events("rope_snap")
    if ctx.has_traj and "broken" in ctx.s0_tr:
        _rope_breaks(ctx)
    if ctx.events:
        cutoff_s = ctx.events[0].time_s + 0.02
        k_sn = min(ctx.n_samples, max(0, int(math.ceil(cutoff_s * SR))))
        ctx.pw_48k[k_sn:] = 0.0
    raise SceneFinished(
        ctx.soft_observation(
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
        )
    )


def _stage_cardboard(ctx):
    """Kraft cardboard score fold."""
    raise SceneFinished(
        ctx.soft_observation(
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
        )
    )


def _paper_bursts(ctx, tear_evs, dcf, act_cf):
    """A burst needs a dominant, rising advance past a refractory gap."""
    threshold = np.maximum(0.30 * np.maximum.accumulate(dcf), 1.0e-5)
    last_tc = -1.0
    for k_c in range(1, len(ctx.t_tr)):
        tk_c = float(ctx.t_tr[k_c])
        if not (0.0 <= tk_c < ctx.duration_s):
            continue
        if not act_cf[k_c] or dcf[k_c] < threshold[k_c]:
            continue
        if dcf[k_c] < dcf[k_c - 1] or (tk_c - last_tc) <= 0.22:
            continue
        if any(0.0 <= tk_c - e.time_s < 0.12 for e in tear_evs):
            continue
        ctx.stored = 0.5 * ctx.release_work(tk_c, max(0.0, last_tc))
        if ctx.stored <= 0.0:
            continue
        tear_evs.append(
            DiscreteStrikeEvent(tk_c, ctx.stored, event_role="paper_tear")
        )
        last_tc = tk_c
    tear_evs.sort(key=lambda e: e.time_s)


def _paper_tear_events(ctx):
    """Emit tear bursts while the crack front keeps advancing."""
    tear_evs = ctx._meter_events("paper_tear")
    if not (ctx.has_traj and "crack_front_m" in ctx.s0_tr):
        return tear_evs
    cf = np.asarray(
        [float(x.get("crack_front_m", 0.0)) for x in ctx.st_tr],
        dtype=np.float64,
    )
    dcf = ctx._advancing(cf)
    act_cf = (dcf > 1.0e-7) & (~ctx.no_c)
    gate = act_cf.astype(np.float64)
    ctx.pw_48k *= _causal_hold_to_48k(ctx.t_tr, gate, ctx.n_samples)
    if np.any(act_cf):
        _paper_bursts(ctx, tear_evs, dcf, act_cf)
        ctx.pw_48k *= 0.5
    return tear_evs


def _stage_paper(ctx):
    """Progressive paper tear."""
    tear_evs = _paper_tear_events(ctx)
    raise SceneFinished(
        ctx.soft_observation(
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
        )
    )


def _wood_rib_events(ctx, fan_evs, crossings, last_rib):
    for idx_r in crossings:
        tr_s = float(ctx.t_tr[idx_r])
        if not (0.0 <= tr_s < ctx.duration_s):
            continue
        if any(0.0 <= tr_s - e.time_s < 0.04 for e in fan_evs):
            continue
        ctx.energy = ctx.release_work(tr_s, last_rib) * 0.18
        if ctx.energy > 0.0:
            fan_evs.append(
                DiscreteStrikeEvent(tr_s, ctx.energy, event_role="fan_rib")
            )
        last_rib = tr_s
    return last_rib


def _wood_fan_ribs(ctx, fan_evs):
    """Emit one snap per 1/12 opening threshold crossing."""
    op_arr = np.asarray(
        [float(x.get("opening", 0.0)) for x in ctx.st_tr],
        dtype=np.float64,
    )
    ctx.dop = np.abs(np.diff(op_arr, prepend=op_arr[0]))
    moving = (ctx.dop > 1.0e-6) & (~ctx.no_c)
    ctx.pw_48k = ctx.pw_48k * _causal_hold_to_48k(
        ctx.t_tr,
        moving.astype(np.float64),
        ctx.n_samples,
    )
    last_rib = 0.0
    for k_rib in range(1, 13):
        threshold = k_rib / 12.0
        above = op_arr >= threshold - 1.0e-6
        below = np.r_[False, op_arr[:-1] < threshold - 1.0e-6]
        crossings = np.flatnonzero(above & below & (~ctx.no_c))
        last_rib = _wood_rib_events(ctx, fan_evs, crossings, last_rib)
    fan_evs.sort(key=lambda e: e.time_s)
    return fan_evs


def _stage_wood_fan(ctx):
    """Wood fan rib snaps."""
    fan_evs = ctx._meter_events("fan_rib")
    if ctx.has_traj and "opening" in ctx.s0_tr:
        fan_evs = _wood_fan_ribs(ctx, fan_evs)
    raise SceneFinished(
        ctx.soft_observation(
            mechanism_kind="soft_deform_fracture",
            soft_submode="wood_fan_snap",
            duration_s=ctx.duration_s,
            n_samples=ctx.n_samples,
            seed=ctx.seed,
            primary_material="hardwood",
            secondary_material="hardwood",
            power_w_48k=0.82 * ctx.pw_48k,
            events=fan_evs,
            provenance_note=f"wood_fan_rib_snaps_{len(fan_evs)}",
        )
    )


def _is_wood_fan(ctx):
    if "wood" not in ctx.ch_mats_flat:
        return False
    return (
        "opening" in ctx.s0_tr
        or "rib" in ctx.ch_mats_flat
        or "fan" in ctx.ch_mats_flat
    )


def _stage_soft_families(ctx):
    """Render tape, rope, paper and crease families."""
    if "hooks" in ctx.ch_mats_flat or "loops" in ctx.ch_mats_flat:
        _stage_velcro(ctx)
    if "rope" in ctx.ch_mats_flat or "braid" in ctx.ch_mats_flat:
        _stage_rope(ctx)
    if "cardboard" in ctx.ch_mats_flat:
        _stage_cardboard(ctx)
    if "paper" in ctx.ch_mats_flat:
        _stage_paper(ctx)
    if _is_wood_fan(ctx):
        _stage_wood_fan(ctx)
