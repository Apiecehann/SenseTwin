"""Deformation branch: final polymer, foam, yarn and fabric families."""
from __future__ import annotations

import math
import numpy as np
from ...evidence.materials import material_name

from ..context import SceneFinished
from ..regex import SR
from ..dsp import _causal_hold_to_48k
from ...core.observation import DiscreteStrikeEvent


def _stage_deform_finalize(ctx):
    """Dispatch the remaining deformation families."""
    if _selects_crinkle(ctx):
        _finish_crinkle(ctx)
    if "open-cell" in ctx.ch_mats_flat:
        _finish_open_cell(ctx)
    if "yarn" in ctx.ch_mats_flat:
        _finish_yarn(ctx)
    if _selects_fabric(ctx):
        _finish_fabric(ctx)
    _finish_dough(ctx)


def _selects_crinkle(ctx):
    """Check the thin-shell compression selection."""
    compression = (ctx.has_traj and "compression" in ctx.s0_tr
                   and "jaw_gap" in ctx.s0_tr)
    return "thin shell" in ctx.ch_mats_flat or compression


def _selects_fabric(ctx):
    """Check the woven/fabric selection."""
    return ("fabric" in ctx.ch_mats_flat or "woven" in ctx.ch_mats_flat
            or "sheet_clamp_left" in ctx.scene_keys)


def _finish_crinkle(ctx):
    """Emit the thin polymer shell buckling family."""
    crinkle_evs = ctx._meter_events("polymer_buckle")
    if ctx.has_traj and "compression" in ctx.s0_tr:
        cp_arr = np.asarray(
            [float(x.get("compression", 0.0)) for x in ctx.st_tr],
            dtype=np.float64)
        dcp = np.abs(np.diff(cp_arr, prepend=cp_arr[0]))
        active = ((dcp > 1.0e-6) & (~ctx.no_c)).astype(np.float64)
        gate = _causal_hold_to_48k(ctx.t_tr, active, ctx.n_samples)
        ctx.pw_48k = ctx.pw_48k * gate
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
                        crinkle_evs.append(DiscreteStrikeEvent(
                            tb_s, ctx.stored, event_role="polymer_buckle"))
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


def _finish_open_cell(ctx):
    """Emit the open-cell foam compression family."""
    ctx.coord = None
    for key in ("pressure", "squeeze", "compression"):
        if key in ctx.s0_tr:
            ctx.coord = key
            break
    if ctx.coord:
        strain = np.array([state[ctx.coord] for state in ctx.st_tr])
        ctx.dt = np.maximum(np.diff(ctx.t_tr, prepend=ctx.t_tr[0]), 1./SR)
        rate = abs(np.diff(strain, prepend=strain[0])) / ctx.dt
        rate = _foam_rate(ctx, strain, rate)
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


def _foam_rate(ctx, strain, rate):
    """Scale foam strain rate by the indented spherical-cap section area."""
    props = ctx.surface
    cap_keys = ("sphere_diameter_m", "pad_area_m2")
    has_cap_props = all(k in props for k in cap_keys)
    if ctx.coord != "squeeze" or not has_cap_props:
        return rate
    if "jaw_gap" not in ctx.s0_tr:
        return rate
    gap = np.array([state["jaw_gap"] for state in ctx.st_tr])
    # The gap just before load onset includes the finger offsets.
    entering = (strain > 0) & (np.r_[0., strain[:-1]] <= 0)
    samples = np.arange(len(gap))
    start = np.maximum(samples - 1, 0)
    ctx.last = np.maximum.accumulate(np.where(entering, start, 0))
    diameter = props["sphere_diameter_m"]
    ctx.diameter = diameter
    ctx.depth = np.clip((gap[ctx.last] - gap)/2, 0., diameter/2)
    # dV/dh of a spherical cap is its current section area.
    section = math.pi*ctx.depth*(diameter - ctx.depth)
    ctx.area = np.minimum(props["pad_area_m2"], section)
    return rate * ctx.area/props["pad_area_m2"]


def _finish_yarn(ctx):
    """Emit the twisted yarn micro-creak family."""
    angular_speed = np.empty(0)
    if _yarn_motion_valid(ctx):
        ctx.pos = np.asarray([sample["contact"] for sample in ctx.valid_traj])
        rot = np.asarray([sample["rotation"] for sample in ctx.valid_traj])
        ctx.dt = np.maximum(np.diff(ctx.t_tr, prepend=ctx.t_tr[0]), 1./SR)
        axial_step = np.diff(ctx.pos, axis=0, prepend=ctx.pos[:1])
        ctx.axial = np.linalg.norm(axial_step, axis=1)/ctx.dt
        # Frobenius distance of successive rotations is 2 sqrt(2) sin(theta/2).
        delta_rot = np.diff(rot, axis=0, prepend=rot[:1])
        chord = np.linalg.norm(delta_rot, axis=(1, 2))
        omega = 2*np.arcsin(np.minimum(1., chord/math.sqrt(8.)))/ctx.dt
        angular_speed = _causal_hold_to_48k(ctx.t_tr, omega, ctx.n_samples)
        ctx.radius = min(ctx.specimen_dims or (.04,))/2
        slip = np.hypot(ctx.axial, ctx.radius*omega)
        ctx.soft_slip_48k = _causal_hold_to_48k(ctx.t_tr, slip, ctx.n_samples)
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


def _yarn_motion_valid(ctx):
    """Check that every valid trajectory sample carries contact and rotation."""
    if not ctx.has_traj:
        return False
    return all("rotation" in sample and "contact" in sample
               for sample in ctx.valid_traj)


def _finish_fabric(ctx):
    """Emit the woven fabric drape, fold or rub family."""
    if "cylinder" in ctx.ch_mats_flat:
        ctx.f_sub = "fabric_drape"
    elif "fold" in ctx.ch_mats_flat:
        ctx.f_sub = "fabric_fold"
    else:
        ctx.f_sub = "fabric_rub"
    evs_f = ctx._meter_events("strap_snap")
    if ctx.has_traj and "opening" in ctx.s0_tr:
        op = np.asarray(
            [float(x.get("opening", 0.0)) for x in ctx.st_tr],
            dtype=np.float64)
        ctx.dop = np.where(~ctx.no_c, ctx._advancing(op), 0.0)
        last_s_t = -1.0
        for k_o in range(1, len(ctx.t_tr)):
            to = float(ctx.t_tr[k_o])
            in_window = 0.0 <= to < ctx.duration_s
            if in_window and ctx.dop[k_o] > 0.010 and (to - last_s_t) > 0.25:
                if not any(0. <= to - e.time_s < 0.08 for e in evs_f):
                    evs_f.append(DiscreteStrikeEvent(
                        time_s=to, energy_j=0.0011, event_role="strap_snap"))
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


def _finish_dough(ctx):
    """Emit the dough/soft-body roll family."""
    is_dough = ("dough" in ctx.ch_mats_flat or "roller" in ctx.ch_mats_flat
                or (ctx.has_traj and "rolled_front" in ctx.s0_tr))
    if is_dough:
        p_soft, s_soft, sub_soft = "dough_soft", "wood_medium", "dough_roll"
    else:
        candidates = [material_name(m) for _, ms in ctx.gen_chs for m in ms]
        named = next((name for name in candidates if name), None)
        p_soft = named or "dough_soft"
        s_soft = "wood_medium"
        sub_soft = "dough_roll"
    note = f"deform_{p_soft}"
    if is_dough:
        note = "viscoelastic_dough_roller_flatten"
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
        provenance_note=note,
    ))
