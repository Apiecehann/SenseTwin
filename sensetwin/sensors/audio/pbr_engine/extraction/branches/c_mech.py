"""Joint evidence branch: drives and mechanism families."""
from __future__ import annotations

import math
import numpy as np
from ...evidence.vessels import bearing_radius
from ...evidence.joints import runtime_joint_drives
from ...material.si.catalog import resolve_si_material
from pathlib import Path

from ..context import SceneFinished
from ..regex import SR
from ..dsp import _causal_hold_to_48k, _causal_zoh_at
from ..evidence_index import _lookup_elastic_release_by_sha
from ..kinematics import (
    _beam_parameters,
    _motion_coordinate,
    _native_articulation,
)
from ...core.observation import DiscreteStrikeEvent


def _stage_joint_drives(ctx):
    """Resolve spring drives and native articulation."""
    thread = "thread" in ctx.ch_mats_flat or "screw" in ctx.ch_mats_flat
    insertion = "key" in ctx.ch_mats_flat or "mortise" in ctx.ch_mats_flat
    if thread or insertion or "hinge" in ctx.scene_keys or any(tok in ctx.ch_mats_flat for tok in ("drawer", "hinge", "runner")):
        sub = ("screw_thread" if thread else "mortise_lock" if insertion else
               "wood_drawer" if any(tok in ctx.ch_mats_flat for tok in ("drawer", "runner")) else "hinge")
        material = {"screw_thread":"metal_screw_thread", "mortise_lock":"brass_mortise_lock",
                    "wood_drawer":"wood_drawer_runner", "hinge":"lubricated_hinge_bearing"}[sub]
        ctx.role = "thread_catch" if thread else "key_entry" if insertion else "primary"
        ctx.radius = bearing_radius(ctx.bodies.get("bulb" if thread else "hinge", {}), ctx.mass_kg,
                                resolve_si_material(material)) if sub in {"screw_thread", "hinge"} else None
        raise SceneFinished(ctx.observation("joint_lugre_and_seal", ctx.duration_s, ctx.n_samples, ctx.seed,
            joint_submode=sub, primary_material=material, secondary_material=material,
            mass_kg=ctx.mass_kg, joint_radius_m=ctx.radius, contact_mu=ctx.contact_mu,
            power_w_48k=ctx.held_pw_j if thread else ctx.pw_48k, verified_non_contact=not ctx.has_drv_activity,
            events=[DiscreteStrikeEvent(float(t), float(e), event_role=ctx.role)
                    for t,e in zip(ctx.t_d, ctx.ee_d) if 0 <= t < ctx.duration_s and e > 0]))
    body_name = next((name for name, body in ctx.sc.items() if name != "robot"
                      and isinstance(body, dict) and body.get("actuators")), None)
    links = ctx.bodies.get(body_name, {}).get("joint_links", {})
    ctx.drives = runtime_joint_drives(ctx.sc[body_name], links) if body_name else {}
    ctx.springs = {name: pair for name, pair in ctx.drives.items()
               if pair[0] and ("spring" in name or len(ctx.drives) == 1)}
    ctx.spring_k = sum(k for k, c in ctx.springs.values()) or None
    ctx.spring_c = sum(c for k, c in ctx.springs.values()) if ctx.springs and all(
        c is not None for k, c in ctx.springs.values()) else None
    ctx.ports = dict(spring_stiffness_n_m=ctx.spring_k, spring_damping_ns_m=ctx.spring_c)
    if ctx.springs and all(n in links for n in ctx.springs):
        ctx.ports["spring_moving_mass_kg"] = sum(links[n]["mass_kg"] for n in ctx.springs)
        faces = [links[n]["dims_m"] for n in ctx.springs if "dims_m" in links[n]]
        if faces:
            ctx.ports["spring_face_dims_m"] = max(faces, key=math.prod)
    native_path = ctx.ev_files.get("native_npz")
    if ctx.resources.get("native_evidence") and native_path is None:
        slug = str(ctx.row.get("id", "")).replace("/", "_")
        native_path = Path(ctx.resources["native_evidence"])/f"{slug}_{ctx.ev_variant}_native.npz"
    ctx.state, ctx.joints = (_native_articulation(native_path, body_name, ctx.t_d, ctx.src_sha, ctx.vid_sha)
                     if body_name else ({}, None))


def _stage_cork_and_ratchet(ctx):
    """Render cork pop and ratchet pawl families."""
    if "cork" in ctx.ch_mats_flat or "bottle" in ctx.ch_mats_flat:
        if not ctx.has_drv_activity:
            raise SceneFinished(ctx.observation(mechanism_kind="joint_lugre_and_seal", joint_submode="cork_bottle", duration_s=ctx.duration_s, n_samples=ctx.n_samples, seed=ctx.seed, verified_non_contact=True))
        ctx.events = []
        ctx.nz_ee = np.flatnonzero(ctx.ee_d > 1.0e-8)
        ctx.clock, ctx.height = _motion_coordinate(ctx.ev_files, "cork_bottom_z_m")
        velocity = (_causal_zoh_at(ctx.clock, np.r_[0., np.diff(ctx.height)/np.diff(ctx.clock)], ctx.t_d)
                    if len(ctx.clock) else np.zeros_like(ctx.t_d))
        for ctx.idx_e in ctx.nz_ee:
            ctx.te = float(ctx.t_d[ctx.idx_e])
            if ctx.te < 0.0 or ctx.te >= ctx.duration_s:
                continue
            e_val = float(ctx.ee_d[ctx.idx_e])
            ctx.role = "cork_pop" if velocity[ctx.idx_e] > 0 else "cork_seat"
            ctx.events.append(DiscreteStrikeEvent(time_s=ctx.te, energy_j=e_val, event_role=ctx.role))
        # Mute friction after each cork_pop until any subsequent cork_seat re-engages the neck.
        pop_intervals = []
        in_popped = False
        pop_start = 0
        for ctx.ev in sorted(ctx.events, key=lambda x: x.time_s):
            ks = min(ctx.n_samples, max(0, int(math.ceil(ctx.ev.time_s * SR))))
            if ctx.ev.event_role == "cork_pop" and not in_popped:
                in_popped = True
                pop_start = ks
            elif ctx.ev.event_role == "cork_seat" and in_popped:
                pop_intervals.append((pop_start, ks))
                in_popped = False
        if in_popped:
            pop_intervals.append((pop_start, ctx.n_samples))
        for a_i, b_i in pop_intervals:
            ctx.pw_48k[a_i:b_i] = 0.0
        ctx.slip = _causal_hold_to_48k(ctx.t_d, velocity, ctx.n_samples)
        ctx.load = np.divide(ctx.pw_48k, ctx.contact_mu*abs(ctx.slip), out=np.zeros_like(ctx.slip),
                         where=(ctx.contact_mu*abs(ctx.slip) > 0.))
        raise SceneFinished(ctx.observation(
            load_n_48k=ctx.load, slip_speed_48k=ctx.slip,
            mechanism_kind="joint_lugre_and_seal",
            joint_submode="cork_bottle",
            duration_s=ctx.duration_s,
            n_samples=ctx.n_samples,
            seed=ctx.seed,
            primary_material="cork",
            secondary_material="glass",
            seal_pressure_scale=1.0,
            power_w_48k=ctx.pw_48k,
            events=ctx.events,
            provenance_note="video_aligned_cork_lugre_and_helmholtz_pop",
        ))
    if "ratchet" in ctx.ch_mats_flat or "pawl" in ctx.ch_mats_flat:
        if not ctx.has_drv_activity:
            raise SceneFinished(ctx.observation(mechanism_kind="joint_lugre_and_seal", joint_submode="ratchet_pawl", duration_s=ctx.duration_s, n_samples=ctx.n_samples, seed=ctx.seed, verified_non_contact=True))
        ctx.events = [
            DiscreteStrikeEvent(
                time_s=float(ctx.t_d[i]),
                energy_j=float(ctx.ee_d[i]),
                event_role="pawl_click",
            )
            for i in np.flatnonzero(ctx.ee_d > 1.0e-8)
            if 0.0 <= float(ctx.t_d[i]) < ctx.duration_s
        ]
        raise SceneFinished(ctx.observation(
            mechanism_kind="joint_lugre_and_seal",
            joint_submode="ratchet_pawl",
            duration_s=ctx.duration_s,
            n_samples=ctx.n_samples,
            seed=ctx.seed,
            primary_material="steel",
            secondary_material="steel",
            power_w_48k=ctx.pw_48k,
            events=ctx.events,
            **ctx.ports,
            **(dict(load_n_48k=_causal_hold_to_48k(ctx.t_d, ctx.state["max_tooth_force"], ctx.n_samples),
                    slip_speed_48k=_causal_hold_to_48k(ctx.t_d, ctx.state["travel_speed"], ctx.n_samples))
               if "max_tooth_force" in ctx.state and "travel_speed" in ctx.state else {}),
            provenance_note=f"ratchet_pawl_{len(ctx.events)}clicks",
        ))


def _stage_tape_and_beam(ctx):
    """Render strip stop and cantilever families."""
    if "retractable strip" in ctx.ch_mats_flat:
        if not ctx.has_drv_activity:
            raise SceneFinished(ctx.observation(mechanism_kind="joint_lugre_and_seal", joint_submode="tape_measure", duration_s=ctx.duration_s, n_samples=ctx.n_samples, seed=ctx.seed, verified_non_contact=True))
        ctx.nz_ee = [int(i) for i in np.flatnonzero(ctx.ee_d > 1.0e-8) if 0.0 <= float(ctx.t_d[i]) < ctx.duration_s]
        ctx.events = []
        ctx.clock, extension = _motion_coordinate(ctx.ev_files, "extension_m")
        ctx.blade = _causal_zoh_at(ctx.clock, extension, ctx.t_d) if len(ctx.clock) else None
        prev_energy = 0.0
        for i_e in ctx.nz_ee:
            ctx.te = float(ctx.t_d[i_e])
            ctx.ej = float(ctx.ee_d[i_e])
            # Causal stop criterion: a stop hook impact releases substantially more energy than a strip tick
            # or occurs on sharp power arrest from prior retraction power.
            prior_pw = float(ctx.pw_d[i_e - 1]) if i_e > 0 else 0.0
            cur_pw = float(ctx.pw_d[i_e])
            is_stop = (ctx.ej >= 0.002) or (prev_energy > 0.0 and ctx.ej > 3.5 * prev_energy) or (prior_pw > 0.01 and cur_pw <= 0.1 * prior_pw)
            if ctx.blade is not None and i_e > 0:
                # Contact packet at the original seated extension during
                # return (the arrest can be reported one frame later).
                is_stop = (math.isclose(ctx.blade[i_e], extension[0], abs_tol=1.e-12)
                           and np.any(ctx.blade[:i_e] > extension[0]))
            ctx.events.append(
                DiscreteStrikeEvent(
                    time_s=ctx.te,
                    energy_j=ctx.ej,
                    event_role="tape_stop" if is_stop else "strip_tick",
                )
            )
            prev_energy = ctx.ej if prev_energy <= 0.0 else 0.7 * prev_energy + 0.3 * ctx.ej
        raise SceneFinished(ctx.observation(
            mechanism_kind="joint_lugre_and_seal",
            joint_submode="tape_measure",
            duration_s=ctx.duration_s,
            n_samples=ctx.n_samples,
            seed=ctx.seed,
            primary_material="steel",
            secondary_material="rigid_chute",
            power_w_48k=ctx.pw_48k,
            events=ctx.events,
            provenance_note="retractable_steel_strip_and_stop",
        ))
    if "steel beam" in ctx.ch_mats_flat or ("clamp" in ctx.ch_mats_flat and "beam" in ctx.scene_keys):
        ctx.el_evs = _lookup_elastic_release_by_sha(ctx.src_sha, ctx.vid_sha, len(ctx.t_d), ctx.resources.get("elastic_evidence"))
        if not ctx.has_drv_activity and not ctx.el_evs and ctx.joints is None:
            raise SceneFinished(ctx.observation(mechanism_kind="joint_lugre_and_seal", joint_submode="cantilever_pluck", duration_s=ctx.duration_s, n_samples=ctx.n_samples, seed=ctx.seed, verified_non_contact=True))
        ctx.fps_auth = ctx._finite_num(ctx.drv_extra_meta.get("fps")) or (ctx._finite_num(ctx.row.get("fps")))
        if ctx.fps_auth is not None and ctx.fps_auth > 0.0:
            ctx.fps_el = ctx.fps_auth
        elif len(ctx.t_d) > 1 and float(ctx.t_d[1] - ctx.t_d[0]) > 0.0:
            ctx.fps_el = float(round(1.0 / float(ctx.t_d[1] - ctx.t_d[0])))
        else:
            ctx.fps_el = 30.0
        ctx.t_origin = float(ctx.t_d[0]) if len(ctx.t_d) else 0.0
        ctx.events = []
        if ctx.el_evs is not None:
            for ctx.e_obj in ctx.el_evs:
                ctx.te = float(ctx.e_obj["time_s"]) if ctx._finite_num(ctx.e_obj.get("time_s")) is not None else (ctx.t_origin + float(ctx.e_obj["frame"]) / max(ctx.fps_el, 1.0))
                ctx.ej = float(ctx.e_obj.get("energy_j") or 0.0)
                if 0.0 <= ctx.te < ctx.duration_s and ctx.ej > 0.0:
                    ctx.events.append(DiscreteStrikeEvent(time_s=ctx.te, energy_j=ctx.ej, event_role="cantilever_pluck"))
        else:
            # Consume discrete measured release packets first.
            for ctx.i in np.flatnonzero(ctx.ee_d > 1.0e-8):
                ctx.ti = float(ctx.t_d[ctx.i])
                if 0.0 <= ctx.ti < ctx.duration_s:
                    ctx.events.append(DiscreteStrikeEvent(time_s=ctx.ti, energy_j=float(ctx.ee_d[ctx.i]), event_role="cantilever_pluck"))
            if ctx.joints is not None and ctx.spring_k and "hand_load" in ctx.state:
                # A freed tip starts with the previous constrained deflection.
                held = ctx.state["hand_load"] > 0.
                for ctx.i in np.flatnonzero(held[:-1] & ~held[1:]) + 1:
                    ctx.energy = .5*ctx.spring_k*float(ctx.joints[ctx.i-1, 0])**2
                    if ctx.ee_d[ctx.i] == 0 and ctx.energy > 0 and ctx.t_d[ctx.i] < ctx.duration_s:
                        ctx.events.append(DiscreteStrikeEvent(float(ctx.t_d[ctx.i]), ctx.energy, event_role="cantilever_pluck"))
        beam_dims, beam_damping = _beam_parameters(ctx.proto)
        raise SceneFinished(ctx.observation(
            mechanism_kind="joint_lugre_and_seal",
            joint_submode="cantilever_pluck",
            duration_s=ctx.duration_s,
            n_samples=ctx.n_samples,
            seed=ctx.seed,
            primary_material="steel",
            secondary_material="steel",
            beam_dims_m=beam_dims,
            beam_damping_ns_m=ctx.spring_c if ctx.spring_c is not None else beam_damping,
            **ctx.ports,
            power_w_48k=ctx.pw_48k,
            events=ctx.events,
            provenance_note="euler_bernoulli_clamped_cantilever",
        ))

