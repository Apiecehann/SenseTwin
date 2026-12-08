"""Fluid branch: immersed body classification."""
from __future__ import annotations

import math
import numpy as np
from ....material.si.catalog import resolve_si_material

from ...context import SceneFinished
from ...regex import SR
from ...dsp import _causal_hold_to_48k, _causal_one_pole_lp
from ....core.observation import DiscreteStrikeEvent


def _stage_fluid_body(ctx):
    """Classify the immersed body motion."""
    ctx.spec_d_fl = ctx.specimen_dims or ctx.bodies.get("specimen", {}).get("dims_m")
    is_rod_stirrer, is_flat_paddle, has_solid_arrival = _fluid_body_kind(ctx)
    ctx.is_horizontal_stir = is_rod_stirrer and (not ctx.is_wall_stir) and (not ctx.is_vessel_pour) and (not ctx.is_fill) and (not ctx.is_slosh)
    is_free_fall_drop = ctx.basin_impact and not (ctx.is_wall_stir or is_rod_stirrer or is_flat_paddle)
    is_paddle_slap = is_flat_paddle and (not ctx.is_wall_stir) and (not ctx.is_vessel_pour) and (not ctx.is_fill) and (not ctx.is_slosh)
    is_generic_liquid_impact = False
    if len(ctx.nz_ee) > 0 and (not ctx.is_wall_stir) and (not ctx.is_vessel_pour) and (not ctx.is_fill) and (not ctx.is_slosh):
        if is_rod_stirrer:
            ctx.is_horizontal_stir = True
        elif is_flat_paddle:
            is_paddle_slap = True
        elif not is_free_fall_drop and has_solid_arrival and ctx.mf_used:
            stir, drop, slap = _classify_arrival_motion(ctx)
            ctx.is_horizontal_stir = ctx.is_horizontal_stir or stir
            is_free_fall_drop = is_free_fall_drop or drop
            is_paddle_slap = is_paddle_slap or slap
        elif not ctx.has_win_pw:
            is_generic_liquid_impact = True
    if is_free_fall_drop:
        _finish_fluid_drop(ctx)
    if is_paddle_slap or (len(ctx.nz_ee) > 0 and is_generic_liquid_impact):
        _finish_surface_slap(ctx, is_paddle_slap)


def _fluid_body_kind(ctx):
    """Resolve the immersed body shape from world-space dimensions."""
    world_d_fl = ctx.spec_d_fl
    if ctx.spec_d_fl and len(ctx.spec_d_fl) == 3 and ctx.mf_used:
        for m0 in ctx.mf_used:
            p0 = m0.get("poses", {}).get("Interaction solid") if isinstance(m0, dict) and isinstance(m0.get("poses"), dict) else None
            if p0 is not None:
                arr0 = np.asarray(p0, dtype=np.float64)
                if arr0.ndim == 2 and arr0.shape[0] >= 3 and arr0.shape[1] >= 3:
                    rot0 = arr0[:3, :3]
                    if np.all(np.isfinite(rot0)) and np.linalg.norm(rot0) > 1.0e-6:
                        proj = np.abs(rot0) @ np.asarray(ctx.spec_d_fl, dtype=np.float64)
                        if np.all(proj > 0.0):
                            world_d_fl = (float(proj[0]), float(proj[1]), float(proj[2]))
                break
    is_rod_stirrer = bool(world_d_fl and len(world_d_fl) == 3 and world_d_fl[2] > 2.0 * max(world_d_fl[0], world_d_fl[1]))
    is_flat_paddle = bool(world_d_fl and len(world_d_fl) == 3 and world_d_fl[2] < 0.45 * min(world_d_fl[0], world_d_fl[1]))
    if ctx.immersed_body in {"spoon", "spatula"}:
        is_rod_stirrer, is_flat_paddle = True, False
    elif ctx.immersed_body == "turner" or ctx.cfg_doc.get("surface_interaction") == "slap":
        is_rod_stirrer, is_flat_paddle = False, True
    elif ctx.immersed_body == "egg":
        is_rod_stirrer, is_flat_paddle = False, False
    has_solid_arrival = (len(ctx.nz_ee) > 0) and ("Interaction solid" in ctx.fl_poses) and (not ctx.is_wall_stir)
    return is_rod_stirrer, is_flat_paddle, has_solid_arrival


def _classify_arrival_motion(ctx):
    """Classify pre-impact motion as stirring, drop or paddle slap."""
    stir = drop = slap = False
    t_ev0 = float(ctx.t_d[ctx.nz_ee[0]])
    # Collect ONLY poses at or before t_ev0 (strict causal prefix — future poses never alter impact routing!).
    t_mf0_raw: float | None = None
    pre_xyz = []
    for idx_m, m in enumerate(ctx.mf_used):
        p_raw = m.get("poses", {}).get("Interaction solid") if isinstance(m, dict) and isinstance(m.get("poses"), dict) else None
        if p_raw is None:
            continue
        arr_p = np.asarray(p_raw, dtype=np.float64)
        if not (arr_p.ndim == 2 and arr_p.shape[0] >= 3 and arr_p.shape[1] >= 4):
            continue
        tm_raw = float(m["time_s"]) if ctx._finite_num(m.get("time_s")) is not None else idx_m * (1.0 / 30.0)
        if t_mf0_raw is None:
            t_mf0_raw = tm_raw
        ctx.tm = (tm_raw - t_mf0_raw + float(ctx.t_d[0])) if (ctx.cropped_trace and t_mf0_raw > float(ctx.t_d[0]) + 1.0e-3) else tm_raw
        if ctx.tm <= t_ev0 + 1.0e-9:
            pre_xyz.append(arr_p[:3, 3])
    if len(pre_xyz) >= 2:
        xyz_pre = np.asarray(pre_xyz, dtype=np.float64)
        i_ev0 = len(xyz_pre) - 1
        pre_lo = max(0, i_ev0 - 6)
        pre_dz = float(xyz_pre[i_ev0, 2] - xyz_pre[pre_lo, 2])
        pre_xy = float(math.hypot(float(np.ptp(xyz_pre[pre_lo : i_ev0 + 1, 0])), float(np.ptp(xyz_pre[pre_lo : i_ev0 + 1, 1]))))
        if pre_xy > 0.028:
            stir = True
        elif pre_dz < -0.015:
            drop = True
        else:
            slap = True
    return stir, drop, slap


def _finish_fluid_drop(ctx):
    """Emit the free-fall object drop into a basin."""
    tau_fl_cont = 0.075 / (max(ctx.visc_cst, 1.0) ** 0.25)
    ctx.raw_pw_48k = _causal_hold_to_48k(ctx.t_d, ctx.pw_d, ctx.n_samples)
    ctx.pw_48k = _causal_one_pole_lp(ctx.raw_pw_48k, tau_fl_cont)
    # A freely dropped body stops supplying work once it seats. Subsequent
    # particle jitter can only modulate the decaying surface-wave energy.
    ctx.clock = np.arange(ctx.n_samples)/SR
    ctx.last = np.searchsorted(ctx.t_d[ctx.nz_ee], ctx.clock, side="right")-1
    if len(ctx.nz_ee):
        age = ctx.clock-ctx.t_d[ctx.nz_ee[np.maximum(ctx.last, 0)]]
        period = 2*math.pi*math.sqrt(ctx.vessel_r_m/(1.841*9.81))
        ctx.pw_48k *= np.where(ctx.last >= 0, np.exp(-np.maximum(age, 0.)/(period/3)), 0.)
    else:
        ctx.pw_48k[:] = 0.
    ctx.pw_48k[ctx.pw_48k < 1.0e-6] = 0.0
    ctx.submerged_mask = ctx.pw_48k > 1.0e-5
    ctx.flow_mod = np.where(ctx.submerged_mask, 0.85, 0.0)
    ctx.bub_rate_48k = np.where(ctx.submerged_mask, np.clip(30.0 * (ctx.pw_48k / 0.08), 0.0, 65.0), 0.0)
    slap_evs = []
    plunge_bubs: list[tuple[float, float, float]] = []
    for ctx.idx_e in ctx.nz_ee:
        ctx.te = float(ctx.t_d[ctx.idx_e])
        ctx.eb = float(ctx.ee_d[ctx.idx_e])
        slap_evs.append(DiscreteStrikeEvent(time_s=ctx.te, energy_j=ctx.eb, event_role="water_slap"))
        # Quadratic drag during submerged travel partitions the entry
        # work between the splash and the damped bottom contact.
        ctx.diameter = min(ctx.spec_d_fl or (.043,))
        basin_dims = ctx.bodies.get("support", {}).get("dims_m")
        ctx.height = basin_dims[2] if basin_dims else ctx.vessel_h_m
        ctx.depth = max(ctx.diameter/2, (ctx.height-ctx.diameter)/2)
        speed = math.sqrt(2*ctx.eb/max(ctx.mass_kg, .001))
        ctx.area = math.pi*(ctx.diameter/2)**2
        drag = resolve_si_material(ctx.fluid_name).density_kg_m3 * .47 * ctx.area
        retained = math.exp(-drag*ctx.depth/max(ctx.mass_kg, .001))
        # Integrating dv/dz = -rho*Cd*A*v/(2*m) along the submerged path.
        exponent = drag*ctx.depth/(2*max(ctx.mass_kg, .001))
        travel_time = ctx.depth/max(speed, .01)*math.expm1(min(exponent, 30.))/max(exponent, 1e-12)
        tap_time = ctx.te + travel_time
        slap_evs[-1].energy_j = ctx.eb*(1-retained)
        if tap_time < ctx.duration_s:
            slap_evs.append(DiscreteStrikeEvent(tap_time, ctx.eb*retained, event_role="submerged_floor"))
        for ctx.off, rb, ab in ((0.012, 0.0044, 0.085), (0.038, 0.0032, 0.062), (0.085, 0.0022, 0.038)):
            if ctx.te + ctx.off < ctx.duration_s:
                plunge_bubs.append((ctx.te + ctx.off, rb, ab))
    plunge_bubs.sort(key=lambda d: d[0])
    raise SceneFinished(ctx.observation(
        mechanism_kind="fluid_basin_stir",
        fluid_submode="object_drop",
        duration_s=ctx.duration_s,
        n_samples=ctx.n_samples,
        seed=ctx.seed,
        primary_material="water_coffee",
        secondary_material="ceramic",
        viscosity_cst=ctx.visc_cst,
        power_w_48k=ctx.pw_48k,
        flow_mod_48k=ctx.flow_mod,
        bubble_rate_48k=ctx.bub_rate_48k,
        submerged_mask_48k=ctx.submerged_mask,
        events=slap_evs,
        droplet_events=plunge_bubs,
        provenance_note="object_plunge_splash_and_cavity_bubble",
    ))


def _finish_surface_slap(ctx, is_paddle_slap):
    """Emit a flat-blade surface slap or a generic liquid impact."""
    tau_fl_cont = 0.075 / (max(ctx.visc_cst, 1.0) ** 0.25)
    ctx.raw_pw_48k = _causal_hold_to_48k(ctx.t_d, ctx.pw_d, ctx.n_samples)
    ctx.pw_48k = _causal_one_pole_lp(ctx.raw_pw_48k, tau_fl_cont)
    ctx.pw_48k[ctx.pw_48k < 1.0e-6] = 0.0
    ctx.submerged_mask = ctx.pw_48k > 1.0e-5
    ctx.flow_mod = np.where(ctx.submerged_mask, 0.95, 0.0)
    ctx.bub_rate_48k = np.where(ctx.submerged_mask, np.clip(22.0 * (ctx.pw_48k / 0.075), 0.0, 48.0), 0.0)
    slap_evs = []
    drops: list[tuple[float, float, float]] = []
    for ctx.idx_e in ctx.nz_ee:
        ctx.te = float(ctx.t_d[ctx.idx_e])
        ctx.eb = float(ctx.ee_d[ctx.idx_e])
        slap_evs.append(DiscreteStrikeEvent(time_s=ctx.te, energy_j=ctx.eb, event_role="water_slap"))
    if is_paddle_slap:
        # The falling edge of wetted work marks withdrawal. Only a blade
        # that has already crossed the surface can carry a draining film.
        ctx.radius = math.sqrt(resolve_si_material(ctx.fluid_name).surface_tension_n_m /
                           (resolve_si_material(ctx.fluid_name).density_kg_m3 * 9.81))
        ctx.fall = math.sqrt(2*max(ctx.spec_d_fl or (.04,))/9.81)
        peak_w = trough_w = 0.
        lifting = False
        quiet_since = None
        for ctx.i in np.flatnonzero(ctx.in_win_d):
            power = ctx.pw_d[ctx.i]
            if ctx.ee_d[ctx.i] > 1e-8:
                peak_w = trough_w = max(power, 1e-5)
                lifting, quiet_since = False, None
            if peak_w <= 0.:
                continue
            peak_w = max(peak_w, power)
            trough_w = min(trough_w, power)
            # The first decaying crest belongs to the downward stroke.
            # Renewed work after that crest drives the return stroke.
            if trough_w < .35*peak_w and power > max(2*trough_w, .12*peak_w):
                lifting = True
            if power > .16*peak_w:
                quiet_since = None
            elif quiet_since is None:
                quiet_since = ctx.t_d[ctx.i]
            if power <= 1e-5 or (lifting and quiet_since is not None and ctx.t_d[ctx.i]-quiet_since >= ctx.fall):
                for multiple in (1., 2.5):
                    ctx.time = float(ctx.t_d[ctx.i]) + multiple*ctx.fall
                    if ctx.time < ctx.duration_s:
                        drops.append((ctx.time, ctx.radius/math.sqrt(multiple), .018/multiple))
                peak_w = 0.
    drops.sort(key=lambda d: d[0])
    raise SceneFinished(ctx.observation(
        mechanism_kind="fluid_basin_stir",
        fluid_submode="surface_slap" if is_paddle_slap else "liquid_impact",
        duration_s=ctx.duration_s,
        n_samples=ctx.n_samples,
        seed=ctx.seed,
        primary_material="water_coffee",
        secondary_material="ceramic",
        viscosity_cst=ctx.visc_cst,
        power_w_48k=ctx.pw_48k,
        flow_mod_48k=ctx.flow_mod,
        bubble_rate_48k=ctx.bub_rate_48k,
        submerged_mask_48k=ctx.submerged_mask,
        events=slap_evs,
        droplet_events=drops,
        provenance_note="flat_hydrodynamic_water_slap_and_lift_drips" if is_paddle_slap else "generic_liquid_surface_impact",
    ))
