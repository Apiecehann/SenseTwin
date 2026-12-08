"""Fluid branch: receiver vessel geometry and fill."""
from __future__ import annotations

import math

import numpy as np

from ....evidence.vessels import funnel_head
from ....material.si.catalog import resolve_si_material
from ...dsp import _causal_hold_to_48k

_GENERAL_KEYS = {
    "radius": ("receiver_radius_m", "receiver_radius"),
    "height": ("receiver_height_m", "receiver_height"),
    "fill": ("receiver_initial_fill_fraction",),
    "prefill": ("receiver_prefill_volume_m3",),
    "capacity": ("receiver_capacity_m3",),
}

_RECEIVER_KEYS = {
    "radius": ("receiver_radius_m", "radius_m", "receiver_radius"),
    "height": ("receiver_height_m", "height_m", "receiver_height"),
    "fill": ("initial_fill_fraction", "receiver_initial_fill_fraction"),
    "prefill": ("prefill_volume_m3", "receiver_prefill_volume_m3"),
    "capacity": ("capacity_m3", "receiver_capacity_m3"),
}


def _vessel_flags(ctx):
    """Classify fill, pour and shake modes and seed the nominal cup size."""
    excluded = (
        ctx.is_fill
        or ctx.is_horizontal_stir
        or ctx.is_wall_stir
        or ctx.immersed_body
    )
    ctx.is_shake_pour = not excluded and (
        ctx.hints.get("cup_receiver") is True or "container" in ctx.ch_mats_flat
    )
    ctx.is_pour_or_fill = ctx.is_fill or ctx.is_vessel_pour or ctx.is_shake_pour
    if ctx.is_fill:
        ctx.cup_r, ctx.cup_h = 0.026, 0.135
    elif ctx.is_pour_or_fill:
        ctx.cup_r, ctx.cup_h = 0.036, 0.108
    else:
        ctx.cup_r, ctx.cup_h = 0.048, 0.120
    ctx.explicit_vessel_dims = False
    receiver_dims = ctx.bodies.get("support", {}).get("dims_m")
    if receiver_dims:
        ctx.cup_r = min(receiver_dims[:2]) / 2.0
        ctx.cup_h = receiver_dims[2]


def _funnel_height(ctx):
    """Extend the fill cup height to the funnel's solid panel stack."""
    if not ctx.is_fill:
        return
    bq_meta = ctx.rc_fluid_meta.get("basin_quadrature")
    if not isinstance(bq_meta, dict):
        return
    funnel = bq_meta.get("funnel")
    panels = funnel.get("solid_panels") if isinstance(funnel, dict) else None
    if not isinstance(panels, list) or len(panels) < 8:
        return
    try:
        z_tops = [
            float(p[0][2]) + float(p[1][2])
            for p in panels[-4:]
            if isinstance(p, list) and len(p) >= 2
        ]
        if z_tops:
            ctx.cup_h = float(np.clip(max(z_tops) - 0.044, 0.06, 0.25))
    except Exception:
        pass


def _apply_geometry_record(ctx, record, keys):
    """Merge one geometry record, returning the capacity it declares."""
    for key in keys["radius"]:
        value = ctx._finite_num(record.get(key))
        if value is not None and value > 0.005:
            ctx.cup_r = value
            ctx.explicit_vessel_dims = True
    for key in keys["height"]:
        value = ctx._finite_num(record.get(key))
        if value is not None and value > 0.015:
            ctx.cup_h = value
            ctx.explicit_vessel_dims = True
    for key in keys["fill"]:
        value = ctx._finite_num(record.get(key))
        if value is not None and 0.0 <= value <= 1.0:
            ctx.explicit_init_fill = value
    for key in keys["prefill"]:
        value = ctx._finite_num(record.get(key))
        if value is not None and value >= 0.0:
            ctx.prefill_vol_m3 = value
    capacity = None
    for key in keys["capacity"]:
        value = ctx._finite_num(record.get(key))
        if value is not None and value > 1.0e-6:
            capacity = value
    return capacity


def _merge_geometry_records(ctx, records, keys):
    capacity = None
    for record in records:
        if not isinstance(record, dict):
            continue
        found = _apply_geometry_record(ctx, record, keys)
        if found is not None:
            capacity = found
    return capacity


def _install_cup_fill(ctx):
    """Fill fraction from receiver-traced liquid fractions."""

    def compute(f_rec_m):
        if ctx.explicit_init_fill is not None:
            rise = np.maximum(f_rec_m - f_rec_m[0], 0.0)
            added = (ctx.liq_vol_m3 / ctx.v_cup_cap_m3) * rise
            return np.clip(ctx.explicit_init_fill + added, 0.0, 0.98)
        inventory = ctx.prefill_vol_m3 + ctx.liq_vol_m3 * f_rec_m
        return np.clip(inventory / ctx.v_cup_cap_m3, 0.0, 0.98)

    ctx._compute_causal_cup_fill = compute


def _install_fallback_fill(ctx):
    """Integrate held power into fill when no receiver trace exists."""

    def fallback(pw_series, scale):
        steps = np.diff(ctx.t_d, prepend=float(ctx.t_d[0]))
        dt_fb = np.maximum(steps, 0.0)
        if len(pw_series):
            prev_pw = np.r_[0.0, pw_series[:-1]]
        else:
            prev_pw = np.zeros(0, dtype=np.float64)
        work_j = np.cumsum(prev_pw * dt_fb)
        cap_factor = 2.5e-4 / max(ctx.v_cup_cap_m3, 1.0e-6)
        gain = scale * min(cap_factor, 10.0)
        return np.clip(ctx.f_init_fallback + (work_j / 0.85) * gain, 0.0, 0.98)

    ctx._causal_fallback_fill = fallback


def _install_jet_power(ctx):
    """Jet power from funnel head when available, else a metered guess."""

    def jet_power():
        flow = ctx.liq_vol_m3 * ctx.q_in_d
        head = funnel_head(ctx.bodies) if ctx.is_fill else None
        if head is not None:
            liquid = resolve_si_material(ctx.hints.get("liquid") or "water")
            return liquid.density_kg_m3 * 9.81 * head * np.maximum(flow, 0.0)
        rise = (flow / 4.5e-5) ** 0.85
        jet = np.clip(0.095 * rise, 0.0, 0.38)
        return np.where(ctx.q_in_d > 0.003, jet, 0.0)

    ctx.receiver_jet_power = jet_power


def _install_jet_metering(ctx):
    """Cap requested impingement power by work already metered."""

    def metered(open_w, enclosed_w):
        requested = _causal_hold_to_48k(ctx.t_d, open_w, ctx.n_samples)
        if not (ctx.has_rec_trace and ctx.has_pw_meter):
            return requested
        available = np.maximum(ctx.pw_d - enclosed_w, 0.0)
        supply = _causal_hold_to_48k(ctx.t_d, available, ctx.n_samples)
        shortfall = np.maximum(0.0, np.cumsum(requested - supply))
        deficit = np.maximum.accumulate(shortfall)
        return np.maximum(0.0, requested - np.diff(deficit, prepend=0.0))

    ctx.metered_jet_at_audio_rate = metered


def _install_obs_finalizer(ctx):
    """Make rendered vessel dimensions and cup mix describe one vessel."""

    def finalize(obs, mix_coef):
        if ctx.explicit_vessel_dims:
            obs.vessel_radius_m = ctx.cup_r
            obs.vessel_height_m = ctx.cup_h
        eff_r = max(obs.vessel_radius_m, 0.008)
        aspect = (obs.vessel_height_m / eff_r - 0.35) / 1.35
        factor = float(np.clip(aspect, 0.15, 1.0))
        if mix_coef > 0.0:
            obs.vessel_cup_mix = round(mix_coef * factor, 4)
        else:
            obs.vessel_cup_mix = 0.0
        return obs

    ctx._finalize_vessel_obs = finalize


def _install_vessel_fill(ctx, capacity):
    """Derive capacity, initial fill and the causal fill helpers."""
    nominal = math.pi * (ctx.cup_r ** 2) * ctx.cup_h
    declared = capacity if capacity is not None else nominal
    ctx.v_cup_cap_m3 = max(declared, 1.0e-6)
    prefill_ratio = ctx.prefill_vol_m3 / ctx.v_cup_cap_m3
    ctx.f_init_fallback = ctx.explicit_init_fill
    if ctx.f_init_fallback is None:
        ctx.f_init_fallback = float(np.clip(prefill_ratio, 0.0, 0.98))
    _install_cup_fill(ctx)
    _install_fallback_fill(ctx)
    _install_jet_power(ctx)
    _install_jet_metering(ctx)
    _install_obs_finalizer(ctx)


def _stage_vessel_geometry(ctx):
    """Resolve the receiver vessel geometry and fill."""
    _vessel_flags(ctx)
    _funnel_height(ctx)
    ctx.explicit_init_fill: float | None = None
    ctx.prefill_vol_m3: float = 0.0
    mj = ctx.mj_doc if isinstance(ctx.mj_doc, dict) else {}
    trace = ctx.fl_trace if isinstance(ctx.fl_trace, dict) else {}
    general = (
        mj.get("condition_geometry"),
        trace or None,
        ctx.drv_extra_meta,
        ctx.row,
    )
    capacity = _merge_geometry_records(ctx, general, _GENERAL_KEYS)
    receiver = (
        mj.get("receiver_geometry"),
        trace.get("receiver_geometry"),
        ctx.drv_extra_meta.get("receiver_geometry"),
        ctx.row.get("receiver_geometry"),
    )
    receiver_capacity = _merge_geometry_records(ctx, receiver, _RECEIVER_KEYS)
    if receiver_capacity is not None:
        capacity = receiver_capacity
    _install_vessel_fill(ctx, capacity)
