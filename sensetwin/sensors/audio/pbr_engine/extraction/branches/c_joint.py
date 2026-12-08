"""Joint evidence branch: archive and kinematics."""
from __future__ import annotations

import math
import numpy as np
from ...evidence.vessels import bearing_radius
from ...evidence.selectors import contact_pair_names, contact_parameters
from ...material.si.catalog import resolve_si_material

from ..context import SceneFinished
from ..channels import _sidecar_metadata
from ..contact_meter import _partition_contact_meter
from ..dsp import _causal_hold_to_48k, _causal_one_pole_lp, _causal_zoh_at
from ..kinematics import (
    _drawer_stops,
    _joint_linear_velocity,
    _keyway_kinematics,
)
from ...core.observation import DiscreteStrikeEvent


def _stage_joint_prelude(ctx):
    """Mask driver activity before joint mechanisms."""
    ctx.in_win_d = (ctx.t_d >= 0.0) & (ctx.t_d < ctx.duration_s)
    ctx.has_drv_activity = bool(np.any(ctx.in_win_d)) and (
        float(np.max(ctx.pw_d[ctx.in_win_d])) > 1.0e-8 or float(np.sum(ctx.ee_d[ctx.in_win_d])) > 1.0e-8
    )
    def _local_dt(ts: np.ndarray, k: int, default_dt: float = 1.0 / 60.0) -> float:
        if k > 0 and k < len(ts):
            d = float(ts[k] - ts[k - 1])
            if math.isfinite(d) and d > 0.0:
                return d
        return default_dt
    ctx._local_dt = _local_dt
    ctx.held_pw_j = _causal_hold_to_48k(ctx.t_d, ctx.pw_d, ctx.n_samples)
    ctx.pw_48k = _causal_one_pole_lp(ctx.held_pw_j, 0.008)
    ctx.pw_48k[ctx.held_pw_j <= 0.0] = 0.0


def _stage_joint_archive(ctx):
    """Open the joint evidence archive."""
    ctx.jz = ctx.files.enter_context(np.load(ctx.joint_npz_path, allow_pickle=True))


def _stage_joint_channels(ctx):
    """Read signed velocity channels from the archive."""
    ctx.sv_signed = np.nan_to_num(np.asarray(ctx.jz["signed_velocity"], dtype=np.float64), nan=0.0)
    ctx.sv = np.abs(ctx.sv_signed)


def _stage_joint_mechanisms(ctx):
    """Resolve the joint kinematics per mechanism family."""
    ctx.t_j = ctx._sidecar_times(ctx.jz, len(ctx.sv), 30.0, "Joint")
    jm = _sidecar_metadata(ctx.jz)
    in_win_j = (ctx.t_j >= 0.0) & (ctx.t_j < ctx.duration_s)
    def normal_from_work(speed, active):
        if "recorded_load_n" in ctx.jz.files:
            measured = np.maximum(np.nan_to_num(np.asarray(ctx.jz["recorded_load_n"], dtype=np.float64), nan=0.0), 0.0)
            if len(measured) == len(ctx.t_j):
                return np.where(active, _causal_hold_to_48k(ctx.t_j, measured, ctx.n_samples), 0.0)
        traction = np.abs(speed) * ctx.contact_mu
        inferred = np.divide(ctx.pw_48k, traction, out=np.zeros_like(traction), where=active & (traction > 0.0))
        # In absence of a measured clamp force, gravity supplies the preload.
        return np.minimum(inferred, ctx.mass_kg*9.81)
    ctx.normal_from_work = normal_from_work
    if "drawer" in ctx.ch_mats_flat or "runner" in ctx.ch_mats_flat:
        act_dr = in_win_j & (ctx.sv > 0.0012)
        if not np.any(act_dr) and not ctx.has_drv_activity:
            raise SceneFinished(ctx.observation(mechanism_kind="joint_lugre_and_seal", joint_submode="wood_drawer", duration_s=ctx.duration_s, n_samples=ctx.n_samples, seed=ctx.seed, verified_non_contact=True))
        vs_48k = _causal_one_pole_lp(_causal_hold_to_48k(ctx.t_j, ctx.sv_signed * act_dr, ctx.n_samples), 0.012)
        act_dr_48k = _causal_hold_to_48k(ctx.t_j, act_dr.astype(np.float64), ctx.n_samples) > 0.5
        vs_48k[~act_dr_48k] = 0.0
        fn_48k = ctx.normal_from_work(vs_48k, act_dr_48k)
        limits = ctx.jz.get("joint_limits_m", ctx.bodies.get("drawer", {}).get("joint_limits_m"))
        if limits is None and ctx.cfg_doc.get("open_distance"):
            limits = (-float(ctx.cfg_doc["open_distance"]), 0.)
        if limits is None and ctx.bodies.get("drawer"):
            # The authored closed position remains a known limit even
            # when a partial asset inventory omits the open stop.
            limits = (-math.inf, 0.)
        ctx.pos = ctx.jz.get("joint_position_m", ctx.jz.get("joint_position"))
        ctx.events = _drawer_stops(ctx.t_j[in_win_j], ctx.sv_signed[in_win_j], ctx.mass_kg, limits,
                              ctx.pos[in_win_j] if ctx.pos is not None else None,
                              tolerance=ctx.cfg_doc.get("closed_tolerance", 0.))
        raise SceneFinished(ctx.observation(
            mechanism_kind="joint_lugre_and_seal",
            joint_submode="wood_drawer",
            duration_s=ctx.duration_s,
            n_samples=ctx.n_samples,
            seed=ctx.seed,
            primary_material="wood_drawer_runner",
            secondary_material="wood_medium",
            load_n_48k=fn_48k,
            slip_speed_48k=vs_48k,
            power_w_48k=ctx.pw_48k,
            events=ctx.events,
            provenance_note="close_miked_wood_drawer_lugre",
        ))
    if "thread" in ctx.ch_mats_flat or "screw" in ctx.ch_mats_flat:
        flank = contact_parameters(ctx.entries, contact_pair_names(ctx.bodies), ctx.bodies,
                                   receiver_children=("nut", "thread"))
        ctx.contact_mu = flank.get("contact_mu", ctx.contact_mu)
        # Strict causal active-twist gating: zero before first driver sample, no lookahead!
        pw_on_j = _causal_zoh_at(ctx.t_d, ctx.pw_d, ctx.t_j)
        ctx.radius = jm.get("radius_m")
        if ctx.radius is None:
            ctx.radius = bearing_radius(ctx.bodies.get("bulb", {}), ctx.mass_kg,
                                    resolve_si_material("metal_screw_thread"))
        linear = _joint_linear_velocity(ctx.sv_signed, jm.get("unit", "rad/s"), ctx.radius)
        # Slip resolution in m/s, common to either recorder convention.
        slip_resolution = .0004
        act_tw = in_win_j & (abs(linear) > slip_resolution)
        if not np.any(act_tw) and not ctx.has_drv_activity:
            raise SceneFinished(ctx.observation(mechanism_kind="joint_lugre_and_seal", joint_submode="screw_thread", duration_s=ctx.duration_s, n_samples=ctx.n_samples, seed=ctx.seed, verified_non_contact=True))
        v_tang_signed = linear*act_tw
        vs_48k = _causal_one_pole_lp(_causal_hold_to_48k(ctx.t_j, v_tang_signed, ctx.n_samples), 0.006)
        active_48k = _causal_hold_to_48k(ctx.t_j, act_tw.astype(np.float64), ctx.n_samples) > 0.5
        vs_48k[~active_48k] = 0.0
        # Keep the meter as the energy drive. The speed resolution
        # regularizes inferred force at a reversal or initial packet.
        # Infer traction from collocated packet measurements. Dividing
        # a fresh wattage by a lagging speed creates a fictitious clamp
        # impulse at every start and reversal.
        packet_speed = _causal_hold_to_48k(ctx.t_j, abs(linear), ctx.n_samples)
        ctx.traction = ctx.contact_mu*np.maximum(packet_speed, slip_resolution)
        fn_48k = np.divide(ctx.held_pw_j, ctx.traction, out=np.zeros_like(ctx.traction),
                           where=active_48k & (ctx.traction > 0))
        for channel in ("clamp_force_n", "recorded_load_n", "recorded_torque_nm", "torque_nm"):
            if channel in ctx.jz:
                force = np.abs(ctx.jz[channel])
                if "torque" in channel:
                    if ctx.contact_mu <= 0:
                        break
                    force = force / (ctx.radius*ctx.contact_mu)
                fn_48k = _causal_hold_to_48k(ctx.t_j, force, ctx.n_samples)*active_48k
                break
        # Causal initial thread-catch tick at first in-window engagement using local elapsed dt.
        ctx.events = [DiscreteStrikeEvent(float(t), float(e), event_role="thread_catch")
                  for t,e in zip(ctx.t_d, ctx.ee_d) if 0 <= t < ctx.duration_s and e > 0.]
        if not ctx.has_ee_meter and np.any(act_tw):
            i0 = int(np.flatnonzero(act_tw)[0])
            ctx.t0 = float(ctx.t_j[i0])
            if 0.0 <= ctx.t0 < ctx.duration_s:
                dt0 = ctx._local_dt(ctx.t_j, i0)
                ctx.events.append(DiscreteStrikeEvent(time_s=ctx.t0, energy_j=float(pw_on_j[i0]) * dt0, event_role="thread_catch"))
        thread_power = ctx.held_pw_j if ctx.has_pw_meter else np.empty(0)
        if ctx.has_pw_meter and not ctx.has_ee_meter:
            thread_power, ctx.events = _partition_contact_meter(ctx.held_pw_j, ctx.events, .006)
        product = (ctx.proto.get("coefficient_changes") or {}).get("approved_product_geometry") or {}
        pitch = ctx._finite_num(jm.get("pitch_m", product.get("pitch_m", ctx.proto.get("pitch_m"))))
        raise SceneFinished(ctx.observation(
            mechanism_kind="joint_lugre_and_seal",
            joint_submode="screw_thread",
            duration_s=ctx.duration_s,
            n_samples=ctx.n_samples,
            seed=ctx.seed,
            joint_radius_m=ctx.radius, thread_pitch_m=max(0., pitch or 0.),
            primary_material="metal_screw_thread",
            secondary_material="copper_spring",
            load_n_48k=fn_48k,
            slip_speed_48k=vs_48k,
            power_w_48k=thread_power,
            events=ctx.events,
            provenance_note="helical_thread_measured_twist",
        ))
    if "key" in ctx.ch_mats_flat or "mortise" in ctx.ch_mats_flat:
        rl = (
            np.maximum(np.nan_to_num(np.asarray(ctx.jz["recorded_load_n"], dtype=np.float64), nan=0.0), 0.0)
            if "recorded_load_n" in ctx.jz.files and len(ctx.jz["recorded_load_n"]) == len(ctx.sv)
            else np.full_like(ctx.sv, ctx.mass_kg * 9.81)
        )
        peg = ctx.bodies.get("peg", {})
        ctx.radius = jm.get("radius_m") or ctx._finite_num(ctx.cfg_doc.get("peg_radius"))
        if ctx.radius is None or ctx.radius <= 0.:
            ctx.radius = (min(peg["dims_m"][:2])/2 if peg.get("dims_m") else
                      bearing_radius(peg, ctx.mass_kg, resolve_si_material("brass_mortise_lock")))
        linear = _joint_linear_velocity(ctx.sv_signed, jm.get("unit", "m/s"), ctx.radius)
        fixture = ctx.bodies.get("socket", {})
        reach = max(peg.get("dims_m") or (2*ctx.radius,)) + max(fixture.get("dims_m") or (ctx.radius,))/2
        linear, rotation, available = _keyway_kinematics(
            ctx.ev_files.get("control_trace"), jm, ctx.t_j, linear, ctx.radius, reach,
            fixture.get("center_m"), ctx.mass_kg)
        active = in_win_j & (rl > 0.) & (linear != 0.)
        vs_48k = _causal_hold_to_48k(ctx.t_j, np.where(active, linear, 0.), ctx.n_samples)
        fn_48k = _causal_hold_to_48k(ctx.t_j, np.where(active, rl, 0.), ctx.n_samples)
        packet_work = np.minimum(ctx.contact_mu*rl*abs(linear), available)
        friction = _causal_hold_to_48k(ctx.t_j, np.where(active, packet_work, 0.), ctx.n_samples)
        # The insertion meter omits sub-resolution rotation. A
        # measured force-speed pair independently resolves that work.
        # Count overlapping measurements of the same port only once.
        if ctx.has_pw_meter:
            friction = (np.where(ctx.held_pw_j > 0., np.minimum(friction, ctx.held_pw_j), friction)
                        if "recorded_load_n" in ctx.jz else np.minimum(friction, ctx.held_pw_j))

        # Unloading a deflected contact releases at most its elastic
        # energy and the work actually supplied during this stroke.
        # Reserve that share locally, including on the unloading sample.
        ctx.stiffness = ctx._finite_num(ctx.cfg_doc.get("contact_ke"))
        ctx.requests = []
        if ctx.stiffness is not None and ctx.stiffness > 0.:
            for ctx.k in np.flatnonzero(active[:-1] & (rl[1:] < rl[:-1])) + 1:
                ctx.dt = ctx._local_dt(ctx.t_j, ctx.k)
                ctx.stored = (rl[ctx.k-1]**2 - rl[ctx.k]**2)/(2*ctx.stiffness)
                # A driven cam can also load a detent through its angular
                # stroke. Release only the fraction of reaction that fell.
                unload = 1.-rl[ctx.k]/rl[ctx.k-1]
                cam_work = ctx.contact_mu*rl[ctx.k-1]*rotation[ctx.k-1]*ctx.dt*unload
                supplied = packet_work[ctx.k-1]*ctx.dt
                ctx.requests.append(DiscreteStrikeEvent(float(ctx.t_j[ctx.k]), min(ctx.stored+cam_work, supplied),
                                                    event_role="detent_release"))
        pw_mortise_48k, ctx.events = _partition_contact_meter(friction, ctx.requests, .010)
        raise SceneFinished(ctx.observation(
            mechanism_kind="joint_lugre_and_seal",
            joint_submode="mortise_lock",
            joint_radius_m=ctx.radius,
            duration_s=ctx.duration_s,
            n_samples=ctx.n_samples,
            seed=ctx.seed,
            primary_material="brass_mortise_lock",
            secondary_material="steel",
            load_n_48k=fn_48k,
            slip_speed_48k=vs_48k,
            power_w_48k=pw_mortise_48k,
            events=ctx.events,
            provenance_note="loaded_keyway_slide_and_detent_release",
        ))
    if "hinge" in ctx.scene_keys or "hinge" in ctx.ch_mats_flat:
        pw_on_h = _causal_zoh_at(ctx.t_d, ctx.pw_d, ctx.t_j)
        if "recorded_load_n" in ctx.jz.files and len(ctx.jz["recorded_load_n"]) == len(ctx.t_j):
            rl_h = np.maximum(np.nan_to_num(np.asarray(ctx.jz["recorded_load_n"], dtype=np.float64), nan=0.0), 0.0)
            act_h = in_win_j & ((ctx.sv > 1.0e-4) | ((ctx.sv > 1.0e-6) & (rl_h > 0.01) & (pw_on_h > 1.0e-8)))
        else:
            act_h = in_win_j & (ctx.sv > 1.0e-4)
        if not np.any(act_h) and not ctx.has_drv_activity:
            raise SceneFinished(ctx.observation(mechanism_kind="joint_lugre_and_seal", joint_submode="hinge", duration_s=ctx.duration_s, n_samples=ctx.n_samples, seed=ctx.seed, verified_non_contact=True))
        bearing = resolve_si_material("lubricated_hinge_bearing")
        ctx.radius = jm.get("radius_m") or bearing_radius(ctx.bodies.get("hinge", {}), ctx.mass_kg, bearing)
        speed_signed = _causal_hold_to_48k(ctx.t_j, _joint_linear_velocity(ctx.sv_signed, jm.get("unit", "rad/s"), ctx.radius)*act_h, ctx.n_samples)
        active_h = _causal_hold_to_48k(ctx.t_j, act_h.astype(np.float64), ctx.n_samples) > 0.5
        speed_signed[~active_h] = 0.0
        # Gate raw power by active_h BEFORE causal LP and reset LP state across rest gaps
        # so stationary power never bleeds onto the first moving sample!
        raw_pw_h = np.where(active_h, ctx.held_pw_j, 0.0)
        pw_h_48k = np.zeros(ctx.n_samples, dtype=np.float64)
        starts_h = np.flatnonzero(active_h & np.r_[True, ~active_h[:-1]])
        ends_h = np.flatnonzero(active_h & np.r_[~active_h[1:], True]) + 1
        for s0_h, s1_h in zip(starts_h, ends_h):
            pw_h_48k[s0_h:s1_h] = _causal_one_pole_lp(raw_pw_h[s0_h:s1_h], 0.008)
        pw_h_48k[raw_pw_h <= 0.0] = 0.0
        if "recorded_load_n" in ctx.jz.files and len(ctx.jz["recorded_load_n"]) == len(ctx.t_j):
            measured_h = np.maximum(np.nan_to_num(np.asarray(ctx.jz["recorded_load_n"], dtype=np.float64), nan=0.0), 0.0)
            fn_h_48k = np.where(active_h, _causal_hold_to_48k(ctx.t_j, measured_h, ctx.n_samples), 0.0)
        else:
            traction_h = np.abs(speed_signed) * ctx.contact_mu
            fn_h_48k = np.minimum(ctx.mass_kg*9.81, np.divide(pw_h_48k, traction_h, out=np.zeros_like(traction_h), where=active_h & (traction_h > 0.0)))
        raise SceneFinished(ctx.observation(
            "joint_lugre_and_seal", ctx.duration_s, ctx.n_samples, ctx.seed,
            joint_submode="hinge",
            joint_radius_m=ctx.radius,
            primary_material=bearing.name,
            secondary_material=bearing.name,
            slip_speed_48k=speed_signed,
            load_n_48k=fn_h_48k,
            power_w_48k=pw_h_48k,
            provenance_note="measured_hinge_rotation",
        ))

