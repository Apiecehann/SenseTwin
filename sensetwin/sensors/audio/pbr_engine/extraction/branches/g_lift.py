"""Liquid branch: viscous film lift submode."""
from __future__ import annotations

import numpy as np

from ..context import SceneFinished
from ..dsp import _causal_hold_to_48k, _causal_one_pole_lp
from ...core.observation import DiscreteStrikeEvent

_FRAME_DT = 1.0 / 30.0


def _frame_time(ctx, record, index):
    """Collapse a frame time onto a uniform fallback grid when missing."""
    value = ctx._finite_num(record.get("time_s"))
    return float(value) if value is not None else index * _FRAME_DT


def _frame_times(ctx, records):
    return np.array(
        [_frame_time(ctx, record, i) for i, record in enumerate(records)],
        dtype=np.float64,
    )


def _strict_fraction(frames, key):
    values = [float(f.get("strict", {}).get(key, 0.0) or 0.0) for f in frames]
    return np.nan_to_num(np.array(values, dtype=np.float64), nan=0.0)


def _lift_events(ctx):
    return [
        DiscreteStrikeEvent(
            time_s=float(ctx.t_d[i]),
            energy_j=float(ctx.ee_d[i]),
            event_role="water_slap",
        )
        for i in ctx.nz_ee
    ]


def _lift_material(visc):
    if visc >= 50.0:
        return "heavy_oil"
    if visc >= 12.0:
        return "viscous_liquid"
    return "water_coffee"


def _breach_signal(outside, carried):
    outside_gain = np.clip((outside - 0.0005) / 0.0025, 0.0, 1.0)
    carried_gain = np.clip((carried - 0.015) / 0.045, 0.0, 1.0)
    return np.maximum(outside_gain, carried_gain)


def _submerged_observation(ctx):
    """Silent submersion: the film never breaches the free surface."""
    return ctx.observation(
        mechanism_kind="fluid_basin_stir",
        fluid_submode="viscous_lift",
        duration_s=ctx.duration_s,
        n_samples=ctx.n_samples,
        seed=ctx.seed,
        verified_non_contact=True,
        primary_material="water_coffee",
        secondary_material="ceramic",
        viscosity_cst=ctx.visc_cst,
        provenance_note="submerged_non_breach_silent",
    )


def _saucer_emergence(ctx, has_events):
    """Emergence ramp tracked from the carried-saucer strict fraction."""
    if not (ctx.af_used and "carried_saucer" in ctx.fl_strict):
        return None
    outside = _strict_fraction(ctx.af_used, "outside_containers_fraction")
    carried = _strict_fraction(ctx.af_used, "carried_saucer")
    ctx.tf_af = _frame_times(ctx, ctx.af_used)
    first = float(ctx.tf_af[0])
    t0 = float(ctx.t_d[0])
    if ctx.cropped_trace and len(ctx.tf_af) > 0 and first > t0 + 1.0e-3:
        ctx.tf_af = ctx.tf_af - first + t0
    breach_sig = _breach_signal(outside, carried)
    if float(np.max(breach_sig)) <= 0.0 and not has_events:
        raise SceneFinished(_submerged_observation(ctx))
    return ctx._causal_zoh_fl(ctx.tf_af, breach_sig, ctx.t_d, pre_val=0.0)


def _motion_emergence(ctx):
    """Emergence ramp tracked from the free-surface rise above the bath."""
    records = ctx.mj_recs
    if len(records) < 2 or not isinstance(records[0].get("bounds_m"), list):
        return None
    tops = [float(r["bounds_m"][1][2]) for r in records]
    z_top = np.array(tops, dtype=np.float64)
    times = _frame_times(ctx, records)
    z_bath0 = float(z_top[0])
    rise = (z_top - (z_bath0 + 0.008)) / 0.012
    levels = np.clip(rise, 0.0, 1.0)
    return ctx._causal_zoh_fl(times, levels, ctx.t_d, pre_val=0.0)


def _finish_lift(ctx, lift_visc, lift_evs, emerge_d):
    """Filter the film-lift power envelope and emit the submode scene."""
    pw_lift_d = np.minimum(ctx.pw_d, 0.22) * emerge_d
    ctx.raw_pw_48k = _causal_hold_to_48k(ctx.t_d, pw_lift_d, ctx.n_samples)
    cutoff = 0.055 if lift_visc < 25.0 else 0.095
    ctx.pw_48k = _causal_one_pole_lp(ctx.raw_pw_48k, cutoff)
    ctx.pw_48k[ctx.raw_pw_48k <= 0.0] = 0.0
    ctx.submerged_mask = ctx.pw_48k > 1.0e-5
    thin_film = lift_visc < 25.0
    flow = 0.65 if thin_film else 0.42
    ctx.flow_mod = np.where(ctx.submerged_mask, flow, 0.0)
    bubble = np.clip(18.0 * (ctx.pw_48k / 0.12), 0.0, 28.0)
    ctx.bub_rate_48k = np.where(ctx.submerged_mask & thin_film, bubble, 0.0)
    raise SceneFinished(
        ctx.observation(
            mechanism_kind="fluid_basin_stir",
            fluid_submode="viscous_lift",
            duration_s=ctx.duration_s,
            n_samples=ctx.n_samples,
            seed=ctx.seed,
            primary_material=_lift_material(lift_visc),
            secondary_material="ceramic",
            viscosity_cst=lift_visc,
            power_w_48k=ctx.pw_48k,
            flow_mod_48k=ctx.flow_mod,
            bubble_rate_48k=ctx.bub_rate_48k,
            submerged_mask_48k=ctx.submerged_mask,
            events=lift_evs,
            provenance_note=f"viscous_film_lift_drain_{lift_visc:.0f}cSt",
        )
    )


def _stage_liquid_lift(ctx):
    """Render the submerged-film lift submode, which always terminates."""
    lift_visc = ctx.visc_cst
    lift_evs = _lift_events(ctx)
    emerge_d = _saucer_emergence(ctx, bool(lift_evs))
    if emerge_d is None:
        emerge_d = _motion_emergence(ctx)
    if emerge_d is None:
        emerge_d = np.ones_like(ctx.pw_d, dtype=np.float64)
    _finish_lift(ctx, lift_visc, lift_evs, emerge_d)
