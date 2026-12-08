"""Contact evidence branch: ridge impulses and slide meter."""
from __future__ import annotations

import numpy as np
from ...evidence.vessels import seam_fraction, seam_panels

from ..debounce import causal_debounce_sliding_load
from ..dsp import _causal_zoh_at
from ...core.observation import DiscreteStrikeEvent


def _stage_ridge_impulses(ctx):
    """Emit causal ridge, seam and perturbation impulses."""
    ctx.eff_slip = np.where(ctx.spin_active_c, np.maximum(ctx.slip_v, ctx.axial_rot_v), ctx.slip_v)
    ctx.signed_direction = np.ones_like(ctx.load)
    if ctx.has_bstate:
        # Orient arc length against the previous moving tangent. A right
        # angle continues the stroke; retracing the path reverses it.
        moving_rows = np.flatnonzero(ctx.in_win_c & (ctx.vxy > .0025))
        if len(moving_rows):
            x, y = ctx.vx[moving_rows], ctx.vy[moving_rows]
            reversal = x[1:]*x[:-1] + y[1:]*y[:-1] < 0.
            directions = np.r_[1., np.cumprod(np.where(reversal, -1., 1.))]
            ctx.signed_direction = _causal_zoh_at(ctx.t_c[moving_rows], directions, ctx.t_c)
            ctx.signed_direction[ctx.signed_direction == 0.] = 1.
        if ctx.b_state.shape[1] >= 13:
            ctx.signed_direction = np.where(ctx.spin_active_c, np.sign(ctx.b_state[:, 12]), ctx.signed_direction)
    if "signed_slip_velocity_m_s" in ctx.cz:
        measured_slip = np.asarray(ctx.cz["signed_slip_velocity_m_s"])
        ctx.signed_direction = np.sign(measured_slip)
        ctx.eff_slip = np.abs(measured_slip)
    else:
        ctx.signed_direction = np.where(ctx.raw_slip < 0., -1., ctx.signed_direction)
    ctx.motion_spd = ctx.eff_slip
    speed_threshold = np.where(ctx.torsional_face, 0., .0025)
    ctx.deb_load, ctx.bridged = causal_debounce_sliding_load(
        ctx.t_c, ctx.load, ctx.motion_spd, ctx.gap_arr, gap_tol_m=0.0018, liftoff_gap_m=0.0020,
        hold_tau_s=0.220, motion_threshold=speed_threshold)
    ctx.rail_load = sum((np.maximum(ctx.cz[key], 0.) for key in ctx.cz.files
                     if ("rail" in key or "guide" in key) and key.endswith("_load_n")), np.zeros_like(ctx.load))
    ctx.active_s = ctx.in_win_c & ((ctx.deb_load > 0.06) | (ctx.rail_load > 0.)) & (ctx.motion_spd > speed_threshold)
    ctx.has_guide_rails = ("guide_left" in ctx.scene_keys) or ("guide_right" in ctx.scene_keys) or ("guide" in ctx.ch_mats_flat and "metal tool" not in ctx.ch_mats_flat)
    ctx.is_ridged = ("ridged" in ctx.ch_mats_flat) or ("ridges" in ctx.ch_mats_flat)
    ctx.is_seam = ("wood" in ctx.ch_mats_flat and "metal" in ctx.ch_mats_flat and len(ctx.gen_chs) >= 2 and not ctx.is_ridged)
    ctx.is_abrasive = ("stone" in ctx.ch_mats_flat) or ("abrasive" in ctx.ch_mats_flat)
    ctx.is_soft_wipe = ("foam" in ctx.ch_mats_flat) or ("soft_wipe" in ctx.ch_mats_flat)
    ctx.is_brush = "brush" in ctx.ch_mats_flat
    ctx.is_stylus = ("metal tool" in ctx.ch_mats_flat and not ctx.has_guide_rails) or ("stylus" in ctx.scene_keys)
    ctx.is_metal_blade = ("metal" in ctx.ch_mats_flat and "blade" in ctx.ch_mats_flat) or ("spatula" in ctx.scene_keys)
    ctx.events = []
    ctx.slide_sub = "wood_spin" if ctx.spin_contact else "planar"
    ctx.p_mat = "hardwood"
    ctx.s_mat = "wood_medium"


_SLIDE_PRESETS = (
    ("is_ridged", ("ridged_scrape", "aluminum", "steel")),
    ("is_seam", ("seam_cross", "hardwood", "aluminum")),
    ("is_abrasive", ("abrasive", "mineral_stone", "hardwood")),
    ("is_soft_wipe", ("soft_wipe", "soft_foam", "porcelain")),
    ("is_brush", ("brush_sweep", "brush_bristle", "hardwood")),
    ("is_stylus", ("stylus", "aluminum", "hardwood")),
    ("is_metal_blade", ("spatula", "aluminum", None)),
)


def _in_clip(ctx, at) -> bool:
    """Timestamp inside the causal clip window."""
    return 0.0 <= at < ctx.duration_s


def _set_slide_preset(ctx, preset) -> None:
    """Apply one family's submode and material pair."""
    ctx.slide_sub, ctx.p_mat = preset[0], preset[1]
    if preset[2] is not None:
        ctx.s_mat = preset[2]


def _apply_slide_preset(ctx) -> None:
    """Submode and materials of the first matching slide family."""
    for flag, preset in _SLIDE_PRESETS:
        if getattr(ctx, flag):
            _set_slide_preset(ctx, preset)
            return


def _stage_slide_meter(ctx):
    """Resolve the per-sample slide work meter."""
    _apply_slide_preset(ctx)
    if ctx.is_ridged:
        ctx.events.extend(_ridge_events(ctx))
    elif ctx.is_seam:
        ctx.events.extend(_seam_events(ctx))


def _ridge_events(ctx):
    """Causal ridge impulses, else peak-confirmed work parcels."""
    channels = [key for key in ctx.cz.files
                if key.startswith("ridge") and key.endswith("_impulse_n_s")]
    if channels and ctx.mass_kg > 0.0:
        return _impulse_ridge_events(ctx, channels)
    return _peak_ridge_events(ctx)


def _impulse_ridge_events(ctx, channels):
    """Each positive impulse packet is its own tooth strike."""
    ctx.impulse = sum(
        np.abs(np.nan_to_num(np.asarray(ctx.cz[key], dtype=np.float64),
                             nan=0.0))
        for key in channels)
    events = []
    for k in range(len(ctx.impulse)):
        at = float(ctx.t_c[k])
        impulse = float(ctx.impulse[k])
        if impulse > 0.0 and _in_clip(ctx, at):
            events.append(DiscreteStrikeEvent(
                at, (impulse**2)/(2.0*ctx.mass_kg), impulse/ctx.mass_kg,
                event_role="ridge_tooth"))
    return events


def _is_power_peak(ctx, k) -> bool:
    """The sample before k is a local power maximum."""
    return ctx.pw_d[k-1] > ctx.pw_d[k-2] and ctx.pw_d[k-1] >= ctx.pw_d[k]


def _peak_work(ctx, k) -> float:
    """Work above the neighbouring samples' mean power."""
    excess = ctx.pw_d[k-1] - 0.5*(ctx.pw_d[k-2] + ctx.pw_d[k])
    return excess*0.5*max(float(ctx.t_d[k] - ctx.t_d[k-2]), 0.0)


def _peak_ridge_events(ctx):
    """Ridge peak confirmed at k when the power drops after k-1."""
    events = []
    for k in range(2, len(ctx.t_d)):
        at = float(ctx.t_d[k])
        if not _in_clip(ctx, at) or not _is_power_peak(ctx, k):
            continue
        work = _peak_work(ctx, k)
        if work > 0.0:
            events.append(DiscreteStrikeEvent(
                at, float(work), event_role="ridge_tooth"))
    return events


def _seam_sides(ctx):
    """Panel side of each sample, if the seam fraction is measurable."""
    if ctx.fraction is None:
        return None
    return (ctx.fraction >= .5).astype(np.int8)


def _sliding_seam_sample(ctx, k) -> bool:
    """Active sliding sample inside the clip window."""
    return bool(ctx.active_s[k]) and _in_clip(ctx, float(ctx.t_c[k]))


def _seam_crossings(ctx):
    """Samples where the active slide crosses a panel boundary."""
    sides = ctx.seam_side_c
    if sides is None:
        return []
    return [float(ctx.t_c[k]) for k in range(1, len(ctx.t_c))
            if _sliding_seam_sample(ctx, k) and sides[k] != sides[k-1]]


def _perturbation_crossings(ctx):
    """First active perturbation above an exponential moving average."""
    seen = 0
    dv_ema = 0.0
    for k in range(1, len(ctx.t_c)):
        if not _sliding_seam_sample(ctx, k):
            continue
        dv = abs(float(ctx.vz[k] - ctx.vz[k-1])) + 0.5*abs(
            float(ctx.vxy[k] - ctx.vxy[k-1]))
        seen += 1
        if seen >= 6 and dv > max(3.5*dv_ema, 0.03):
            return [float(ctx.t_c[k])]
        dv_ema = _dv_ema(dv_ema, dv, seen)
    return []


def _dv_ema(previous, dv, seen):
    """Exponential moving average, seeded by the first sample."""
    return 0.85*previous + 0.15*dv if seen > 1 else dv


def _seam_tick(ctx, at):
    """Work to lift the loaded leading edge over a panel step."""
    k = np.searchsorted(ctx.t_c, at)
    panels = seam_panels(ctx.support)
    step = (abs(panels[0][1][1, 2] - panels[1][1][1, 2])
            if len(panels) == 2 else 0.)
    rise = .5*ctx.mass_kg*(float(ctx.vz[k] - ctx.vz[max(k-1, 0)]))**2
    energy = min(.5*ctx.mass_kg*float(ctx.motion_spd[k])**2,
                 ctx.deb_load[k]*step + rise)
    if energy <= 0.0:
        return None
    return DiscreteStrikeEvent(at, energy, event_role="seam_tick")


def _crossings(ctx):
    """Seam crossings, falling back to the online perturbation detector."""
    crossings = _seam_crossings(ctx)
    if crossings or ctx.seam_side_c is not None:
        return crossings
    if not np.any(ctx.active_s):
        return []
    return _perturbation_crossings(ctx)


def _seam_events(ctx):
    """Causal seam crossings, else an online perturbation detector."""
    ctx.support = ctx.bodies.get("support", {})
    ctx.fraction = seam_fraction(
        ctx.support, ctx.cz,
        ctx.b_state[:, :3] if ctx.has_bstate else None)
    ctx.seam_side_c = _seam_sides(ctx)
    ticks = (_seam_tick(ctx, at) for at in _crossings(ctx))
    return [tick for tick in ticks if tick is not None]
