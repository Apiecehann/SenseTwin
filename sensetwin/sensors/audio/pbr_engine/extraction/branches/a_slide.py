"""Contact evidence branch: ridge impulses and slide meter."""
from __future__ import annotations

import numpy as np
from ...evidence_geometry import seam_fraction, seam_panels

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


def _stage_slide_meter(ctx):
    """Resolve the per-sample slide work meter."""
    if ctx.is_ridged:
        ctx.slide_sub = "ridged_scrape"
        ctx.p_mat = "aluminum"
        ctx.s_mat = "steel"
        # Strictly causal ridge impulse emission: emit each positive impulse packet
        # on its own timestamp without peeking at k+1 or fabricating a drop at clip end.
        ridge_channels = [key for key in ctx.cz.files if key.startswith("ridge") and key.endswith("_impulse_n_s")]
        if ridge_channels and ctx.mass_kg > 0.0:
            ctx.impulse = sum(np.abs(np.nan_to_num(np.asarray(ctx.cz[key], dtype=np.float64), nan=0.0)) for key in ridge_channels)
            for ctx.k in range(len(ctx.impulse)):
                ctx.tk = float(ctx.t_c[ctx.k])
                if ctx.tk < 0.0 or ctx.tk >= ctx.duration_s:
                    continue
                jk = float(ctx.impulse[ctx.k])
                if jk > 0.0:
                    ctx.events.append(DiscreteStrikeEvent(ctx.tk, (jk ** 2) / (2.0 * ctx.mass_kg), jk / ctx.mass_kg, event_role="ridge_tooth"))
        else:
            # Causal ridge peak confirmation: confirm peak at k when power drops after k-1.
            for ctx.k in range(2, len(ctx.t_d)):
                ctx.tk = float(ctx.t_d[ctx.k])
                if ctx.tk < 0.0 or ctx.tk >= ctx.duration_s:
                    continue
                if ctx.pw_d[ctx.k - 1] > ctx.pw_d[ctx.k - 2] and ctx.pw_d[ctx.k - 1] >= ctx.pw_d[ctx.k]:
                    excess = ctx.pw_d[ctx.k - 1] - 0.5 * (ctx.pw_d[ctx.k - 2] + ctx.pw_d[ctx.k])
                    ctx.work = excess * 0.5 * max(float(ctx.t_d[ctx.k] - ctx.t_d[ctx.k - 2]), 0.0)
                    if ctx.work > 0.0:
                        ctx.events.append(DiscreteStrikeEvent(ctx.tk, float(ctx.work), event_role="ridge_tooth"))
    elif ctx.is_seam:
        ctx.slide_sub = "seam_cross"
        ctx.p_mat = "hardwood"
        ctx.s_mat = "aluminum"
        # Causal seam-crossing detector supporting bidirectional crossings across panel boundaries.
        seam_cross_times: list[float] = []
        ctx.seam_side_c: np.ndarray | None = None
        ctx.support = ctx.bodies.get("support", {})
        ctx.fraction = seam_fraction(ctx.support, ctx.cz, ctx.b_state[:, :3] if ctx.has_bstate else None)
        if ctx.fraction is not None:
            ctx.seam_side_c = (ctx.fraction >= .5).astype(np.int8)
            for ctx.k in range(1, len(ctx.t_c)):
                ctx.tk = float(ctx.t_c[ctx.k])
                if ctx.tk < 0.0 or ctx.tk >= ctx.duration_s or not ctx.active_s[ctx.k]:
                    continue
                if ctx.seam_side_c[ctx.k] != ctx.seam_side_c[ctx.k - 1]:
                    seam_cross_times.append(ctx.tk)
        if not seam_cross_times and ctx.seam_side_c is None and np.any(ctx.active_s):
            # Causal online perturbation detector over active sliding samples (no future lookahead).
            seen_act = 0
            dv_ema = 0.0
            for ctx.k in range(1, len(ctx.t_c)):
                ctx.tk = float(ctx.t_c[ctx.k])
                if ctx.tk < 0.0 or ctx.tk >= ctx.duration_s or not ctx.active_s[ctx.k]:
                    continue
                dv = abs(float(ctx.vz[ctx.k] - ctx.vz[ctx.k - 1])) + 0.5 * abs(float(ctx.vxy[ctx.k] - ctx.vxy[ctx.k - 1]))
                seen_act += 1
                if seen_act >= 6 and dv > max(3.5 * dv_ema, 0.03):
                    seam_cross_times.append(ctx.tk)
                    break
                dv_ema = 0.85 * dv_ema + 0.15 * dv if seen_act > 1 else dv
        for t_sm in seam_cross_times:
            if 0.0 <= t_sm < ctx.duration_s:
                ctx.k = np.searchsorted(ctx.t_c, t_sm)
                panels = seam_panels(ctx.support)
                ctx.step = abs(panels[0][1][1,2]-panels[1][1][1,2]) if len(panels)==2 else 0.
                # Work to lift the loaded leading edge is bounded by incident kinetic energy.
                ctx.energy = min(.5*ctx.mass_kg*ctx.motion_spd[ctx.k]**2,
                             ctx.deb_load[ctx.k]*ctx.step + .5*ctx.mass_kg*(ctx.vz[ctx.k]-ctx.vz[max(ctx.k-1,0)])**2)
                if ctx.energy > 0:
                    ctx.events.append(DiscreteStrikeEvent(t_sm, ctx.energy, event_role="seam_tick"))
    elif ctx.is_abrasive:
        ctx.slide_sub = "abrasive"
        ctx.p_mat = "mineral_stone"
        ctx.s_mat = "hardwood"
    elif ctx.is_soft_wipe:
        ctx.slide_sub = "soft_wipe"
        ctx.p_mat = "soft_foam"
        ctx.s_mat = "porcelain"
    elif ctx.is_brush:
        ctx.slide_sub = "brush_sweep"
        ctx.p_mat = "brush_bristle"
        ctx.s_mat = "hardwood"
    elif ctx.is_stylus:
        ctx.slide_sub = "stylus"
        ctx.p_mat = "aluminum"
        ctx.s_mat = "hardwood"
    elif ctx.is_metal_blade:
        ctx.slide_sub = "spatula"
        ctx.p_mat = "aluminum"

