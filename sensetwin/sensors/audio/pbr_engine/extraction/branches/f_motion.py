"""Deformation motion gating: power smoothing and contact masks."""
from __future__ import annotations

import numpy as np

from ...core.observation import DiscreteStrikeEvent
from ..dsp import _causal_hold_to_48k, _causal_one_pole_lp, _causal_zoh_at
from ..regex import SR

def _soft_power(ctx):
    """Smoothed soft-body power and its contact-gated twin."""
    held = _causal_hold_to_48k(ctx.t_d, ctx.pw_d, ctx.n_samples)
    ctx.pw_48k = _causal_one_pole_lp(held, 0.010)
    ctx.pw_48k[held <= 0.0] = 0.0
    ctx.soft_slip_48k = np.zeros(0, dtype=np.float64)
    if ctx.has_traj and np.any(ctx.no_c):
        gate = _causal_zoh_at(ctx.t_tr, (~ctx.no_c).astype(np.float64), ctx.t_d)
        ctx.pw_d_contact = ctx.pw_d * (gate > 0.5)
    else:
        ctx.pw_d_contact = ctx.pw_d


def _install_release_work(ctx):
    """Work delivered between two stamps, from the gated contact power."""

    def release_work(stamp, previous):
        right = np.minimum(np.r_[ctx.t_d[1:], ctx.duration_s], stamp)
        left = np.maximum(ctx.t_d, previous)
        return float(ctx.pw_d_contact @ np.maximum(right - left, 0.0))

    ctx.release_work = release_work


def _install_meter_events(ctx):
    """Install the metered event factory."""

    def meter_events(role):
        return [
            DiscreteStrikeEvent(
                time_s=float(ctx.t_d[i]),
                energy_j=float(ctx.ee_d[i]),
                event_role=role,
            )
            for i in ctx.nz_ee
        ]

    ctx._meter_events = meter_events


def _cloth_gate(ctx):
    """Relative cloth/tool slip gates the rub power."""
    up = np.asarray(
        [float(x.get("upper_cloth_x_m", 0.0)) for x in ctx.st_tr],
        dtype=np.float64,
    )
    lo = np.asarray(
        [float(x.get("lower_cloth_x_m", 0.0)) for x in ctx.st_tr],
        dtype=np.float64,
    )
    tl = np.asarray(
        [float(x.get("tool_x_m", up[i])) for i, x in enumerate(ctx.st_tr)],
        dtype=np.float64,
    )
    pr = np.asarray(
        [float(x.get("pressure_fraction", 1.0)) for x in ctx.st_tr],
        dtype=np.float64,
    )
    pr = np.clip(pr, 0.0, 1.0)
    rel_ul = up - lo
    rel_tu = tl - up
    # Prepend the initial offset so stationary cloth produces zero rub.
    distance = np.maximum(
        np.abs(np.diff(rel_ul, prepend=rel_ul[0])),
        np.abs(np.diff(rel_tu, prepend=rel_tu[0])),
    )
    ctx.dt = np.maximum(np.diff(ctx.t_tr, prepend=ctx.t_tr[0]), 1.0 / SR)
    active = (distance * pr > 1.0e-7) & ~ctx.no_c
    ctx.soft_slip_48k = _causal_hold_to_48k(
        ctx.t_tr,
        distance / ctx.dt,
        ctx.n_samples,
    )
    ctx.pw_48k *= _causal_hold_to_48k(
        ctx.t_tr,
        active.astype(np.float64),
        ctx.n_samples,
    )


def _roll_gate(ctx, key):
    """A rolling or travelling tool only rubs while it touches."""
    trav = np.asarray(
        [float(x.get(key, 0.0)) for x in ctx.st_tr],
        dtype=np.float64,
    )
    lift = np.asarray(
        [float(x.get("lift", 0.0)) for x in ctx.st_tr],
        dtype=np.float64,
    )
    press = np.asarray(
        [float(x.get("pressure", 1.0)) for x in ctx.st_tr],
        dtype=np.float64,
    )
    moving = np.abs(np.diff(trav, prepend=trav[0])) > 1.0e-7
    active = moving & (lift <= 1.0e-5) & (press > 0.0) & (~ctx.no_c)
    ctx.pw_48k *= _causal_hold_to_48k(
        ctx.t_tr,
        active.astype(np.float64),
        ctx.n_samples,
    )


def _peel_gate(ctx):
    """Peel speed from the advancing front."""
    fm = np.asarray(
        [float(x.get("front_m", 0.0)) for x in ctx.st_tr],
        dtype=np.float64,
    )
    dfm = ctx._advancing(fm)
    dt_tr = np.maximum(
        np.diff(ctx.t_tr, prepend=ctx.t_tr[0] - 1.0 / 30.0),
        1.0e-4,
    )
    moving = (dfm > 1.0e-7) & (~ctx.no_c)
    peel_v = np.where(moving, dfm / dt_tr, 0.0)
    ctx.soft_slip_48k = _causal_hold_to_48k(ctx.t_tr, peel_v, ctx.n_samples)
    ctx.pw_48k *= _causal_hold_to_48k(
        ctx.t_tr,
        moving.astype(np.float64),
        ctx.n_samples,
    )


def _soft_motion_gating(ctx):
    """Gate the driver power by the recorded tool contact."""
    if not ctx.has_traj:
        return
    if np.any(ctx.no_c):
        ctx.pw_48k *= _causal_hold_to_48k(
            ctx.t_tr,
            (~ctx.no_c).astype(np.float64),
            ctx.n_samples,
        )
    if "upper_cloth_x_m" in ctx.s0_tr and "lower_cloth_x_m" in ctx.s0_tr:
        _cloth_gate(ctx)
    elif "rolled_front" in ctx.s0_tr or "travel" in ctx.s0_tr:
        key = "travel" if "travel" in ctx.s0_tr else "rolled_front"
        _roll_gate(ctx, key)
    elif "front_m" in ctx.s0_tr:
        _peel_gate(ctx)
