"""Joint branch: drives and mechanism families."""
from __future__ import annotations

import math
import numpy as np
from ....evidence.vessels import bearing_radius
from ....evidence.joints import runtime_joint_drives
from ....material.si.catalog import resolve_si_material
from pathlib import Path

from ...context import SceneFinished
from ...regex import SR
from ...contact_meter import _drive_strikes
from ...setup import _seal_observation
from ...dsp import _causal_hold_to_48k, _causal_zoh_at
from ...evidence_index import _lookup_elastic_release_by_sha
from ...kinematics import (
    _beam_parameters,
    _motion_coordinate,
    _native_articulation,
)
from ....core.observation import DiscreteStrikeEvent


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
        events = [DiscreteStrikeEvent(float(t), float(e), event_role=ctx.role)
                  for t, e in zip(ctx.t_d, ctx.ee_d)
                  if 0 <= t < ctx.duration_s and e > 0]
        raise SceneFinished(_seal_observation(
            ctx, sub, primary_material=material, secondary_material=material,
            mass_kg=ctx.mass_kg, joint_radius_m=ctx.radius,
            contact_mu=ctx.contact_mu,
            power_w_48k=ctx.held_pw_j if thread else ctx.pw_48k,
            verified_non_contact=not ctx.has_drv_activity, events=events))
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
            raise SceneFinished(_seal_observation(
                ctx, "cork_bottle", verified_non_contact=True))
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
        raise SceneFinished(_seal_observation(
            ctx, "cork_bottle", load_n_48k=ctx.load, slip_speed_48k=ctx.slip,
            primary_material="cork", secondary_material="glass",
            seal_pressure_scale=1.0, power_w_48k=ctx.pw_48k,
            events=ctx.events,
            provenance_note="video_aligned_cork_lugre_and_helmholtz_pop"))
    if "ratchet" in ctx.ch_mats_flat or "pawl" in ctx.ch_mats_flat:
        if not ctx.has_drv_activity:
            raise SceneFinished(_seal_observation(
                ctx, "ratchet_pawl", verified_non_contact=True))
        ctx.events = _drive_strikes(ctx, "pawl_click")
        loads = {}
        if "max_tooth_force" in ctx.state and "travel_speed" in ctx.state:
            loads = dict(
                load_n_48k=_causal_hold_to_48k(
                    ctx.t_d, ctx.state["max_tooth_force"], ctx.n_samples),
                slip_speed_48k=_causal_hold_to_48k(
                    ctx.t_d, ctx.state["travel_speed"], ctx.n_samples))
        raise SceneFinished(_seal_observation(
            ctx, "ratchet_pawl", primary_material="steel",
            secondary_material="steel", power_w_48k=ctx.pw_48k,
            events=ctx.events, **ctx.ports, **loads,
            provenance_note=f"ratchet_pawl_{len(ctx.events)}clicks"))


def _stage_tape_and_beam(ctx):
    """Render strip stop and cantilever families."""
    if "retractable strip" in ctx.ch_mats_flat:
        _stage_tape_measure(ctx)
    if "steel beam" in ctx.ch_mats_flat or (
            "clamp" in ctx.ch_mats_flat and "beam" in ctx.scene_keys):
        _stage_cantilever(ctx)


def _stage_tape_measure(ctx):
    """Retractable steel strip: ticks and the stop hook."""
    if not ctx.has_drv_activity:
        raise SceneFinished(_seal_observation(
            ctx, "tape_measure", verified_non_contact=True))
    ctx.nz_ee = [int(i) for i in np.flatnonzero(ctx.ee_d > 1.0e-8)
                 if 0.0 <= float(ctx.t_d[i]) < ctx.duration_s]
    ctx.clock, extension = _motion_coordinate(ctx.ev_files, "extension_m")
    ctx.blade = (_causal_zoh_at(ctx.clock, extension, ctx.t_d)
                 if len(ctx.clock) else None)
    ctx.events = _strip_events(ctx, extension)
    raise SceneFinished(_seal_observation(
        ctx, "tape_measure", primary_material="steel",
        secondary_material="rigid_chute", power_w_48k=ctx.pw_48k,
        events=ctx.events,
        provenance_note="retractable_steel_strip_and_stop"))


def _strip_events(ctx, extension):
    """Causal stop hits and strip ticks from the metered drive."""
    events = []
    prev_energy = 0.0
    for i_e in ctx.nz_ee:
        energy = float(ctx.ee_d[i_e])
        role = ("tape_stop" if _is_stop_hit(ctx, i_e, extension, prev_energy)
                else "strip_tick")
        events.append(DiscreteStrikeEvent(
            time_s=float(ctx.t_d[i_e]), energy_j=energy, event_role=role))
        prev_energy = (energy if prev_energy <= 0.0
                       else 0.7*prev_energy + 0.3*energy)
    return events


def _is_stop_hit(ctx, i_e, extension, prev_energy) -> bool:
    """A stop hook impact, rather than the strip's own tick."""
    if ctx.blade is not None and i_e > 0:
        return _returns_to_seat(ctx, i_e, extension)
    if _energy_arrest(ctx, i_e, prev_energy):
        return True
    return _power_arrest(ctx, i_e)


def _energy_arrest(ctx, i_e, prev_energy) -> bool:
    """A stop releases substantially more energy than a strip tick."""
    energy = float(ctx.ee_d[i_e])
    surge = prev_energy > 0.0 and energy > 3.5*prev_energy
    return energy >= 0.002 or surge


def _power_arrest(ctx, i_e) -> bool:
    """Sharp power arrest from the previous retraction frame."""
    if i_e <= 0:
        return False
    prior = float(ctx.pw_d[i_e - 1])
    return prior > 0.01 and float(ctx.pw_d[i_e]) <= 0.1*prior


def _returns_to_seat(ctx, i_e, extension) -> bool:
    """Contact packet at the original seated extension during return."""
    seated = math.isclose(ctx.blade[i_e], extension[0], abs_tol=1.e-12)
    return bool(seated and np.any(ctx.blade[:i_e] > extension[0]))


def _stage_cantilever(ctx):
    """Clamped steel cantilever: pluck packets and beam radiation."""
    ctx.el_evs = _lookup_elastic_release_by_sha(
        ctx.src_sha, ctx.vid_sha, len(ctx.t_d),
        ctx.resources.get("elastic_evidence"))
    if not ctx.has_drv_activity and not ctx.el_evs and ctx.joints is None:
        raise SceneFinished(_seal_observation(
            ctx, "cantilever_pluck", verified_non_contact=True))
    ctx.fps_el = _cantilever_fps(ctx)
    ctx.t_origin = float(ctx.t_d[0]) if len(ctx.t_d) else 0.0
    ctx.events = _cantilever_events(ctx)
    beam_dims, beam_damping = _beam_parameters(ctx.proto)
    raise SceneFinished(_seal_observation(
        ctx, "cantilever_pluck", primary_material="steel",
        secondary_material="steel", beam_dims_m=beam_dims,
        beam_damping_ns_m=(ctx.spring_c if ctx.spring_c is not None
                           else beam_damping),
        power_w_48k=ctx.pw_48k, events=ctx.events,
        provenance_note="euler_bernoulli_clamped_cantilever", **ctx.ports))


def _cantilever_fps(ctx) -> float:
    """Authoritative frame rate, else the telemetry cadence, else 30."""
    auth = (ctx._finite_num(ctx.drv_extra_meta.get("fps"))
            or ctx._finite_num(ctx.row.get("fps")))
    if auth is not None and auth > 0.0:
        return float(auth)
    step = float(ctx.t_d[1] - ctx.t_d[0]) if len(ctx.t_d) > 1 else 0.0
    return float(round(1.0/step)) if step > 0.0 else 30.0


def _cantilever_events(ctx):
    """Release packets: measured elastic evidence, else metered drives."""
    if ctx.el_evs is not None:
        return _elastic_release_events(ctx)
    events = _measured_release_events(ctx)
    if ctx.joints is not None and ctx.spring_k and "hand_load" in ctx.state:
        events.extend(_deflection_release_events(ctx))
    return events


def _elastic_release_events(ctx):
    """Measured elastic release packets timed against the clip origin."""
    events = []
    for e_obj in ctx.el_evs:
        time_s = ctx._finite_num(e_obj.get("time_s"))
        if time_s is not None:
            at = float(e_obj["time_s"])
        else:
            at = ctx.t_origin + float(e_obj["frame"])/max(ctx.fps_el, 1.0)
        energy = float(e_obj.get("energy_j") or 0.0)
        if 0.0 <= at < ctx.duration_s and energy > 0.0:
            events.append(DiscreteStrikeEvent(
                time_s=at, energy_j=energy, event_role="cantilever_pluck"))
    return events


def _measured_release_events(ctx):
    """Discrete measured release packets, consumed before derived ones."""
    return _drive_strikes(ctx, "cantilever_pluck")


def _deflection_release_events(ctx):
    """A freed tip starts with the previous constrained deflection."""
    events = []
    held = ctx.state["hand_load"] > 0.
    for i in np.flatnonzero(held[:-1] & ~held[1:]) + 1:
        energy = .5*ctx.spring_k*float(ctx.joints[i - 1, 0])**2
        if ctx.ee_d[i] == 0 and energy > 0 and ctx.t_d[i] < ctx.duration_s:
            events.append(DiscreteStrikeEvent(
                float(ctx.t_d[i]), energy, event_role="cantilever_pluck"))
    return events
