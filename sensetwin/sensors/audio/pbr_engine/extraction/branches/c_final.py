"""Joint evidence branch: plug extraction and finalize."""
from __future__ import annotations

import numpy as np

from ..context import SceneFinished
from ..dsp import _causal_hold_to_48k
from ..evidence_index import _lookup_elastic_release_by_sha
from ...core.observation import DiscreteStrikeEvent


def _stage_plug_and_finalize(ctx):
    """Render plug extraction and finish the joint observation."""
    if "copper" in ctx.ch_mats_flat or "plug" in ctx.scene_keys:
        if not ctx.has_drv_activity and ctx.joints is None:
            raise SceneFinished(ctx.observation(mechanism_kind="joint_lugre_and_seal", joint_submode="interference_plug", duration_s=ctx.duration_s, n_samples=ctx.n_samples, seed=ctx.seed, verified_non_contact=True))
        ctx.events = []
        ctx.load = np.zeros_like(ctx.t_d)
        ctx.slip = np.zeros_like(ctx.t_d)
        if ctx.joints is not None and len(ctx.springs) == ctx.joints.shape[1] and "shaft_force" in ctx.state:
            # The symmetric spring sum is permutation invariant when the
            # archived joint matrix omits its column names.
            if "joint_names" in ctx.state:
                ctx.stiffness = np.array([ctx.springs[n][0] for n in ctx.state["joint_names"]])
            elif len({pair[0] for pair in ctx.springs.values()}) == 1:
                ctx.stiffness = next(iter(ctx.springs.values()))[0]
            else:
                raise ValueError("Asymmetric jaws require named joint displacement channels")
            ctx.stored = .5*np.sum(ctx.stiffness*ctx.joints**2, axis=1)
            ctx.engaged = ctx.state["shaft_force"] > 0.
            ctx.load = np.where(ctx.engaged, np.sum(ctx.stiffness*abs(ctx.joints), axis=1), 0.)
            ctx.slip = np.where(ctx.engaged, ctx.state["plug_speed"], 0.)
            for ctx.i in np.flatnonzero(ctx.engaged[:-1] & ~ctx.engaged[1:]) + 1:
                released = ctx.stored[ctx.i-1] - ctx.stored[ctx.i]
                if released > 0 and ctx.t_d[ctx.i] < ctx.duration_s:
                    ctx.events.append(DiscreteStrikeEvent(float(ctx.t_d[ctx.i]), float(released), event_role="jaw_snap"))
        ctx.work = np.minimum(ctx.pw_d, ctx.contact_mu*ctx.load*abs(ctx.slip))
        raise SceneFinished(ctx.observation(
            mechanism_kind="joint_lugre_and_seal",
            joint_submode="interference_plug",
            duration_s=ctx.duration_s,
            n_samples=ctx.n_samples,
            seed=ctx.seed,
            primary_material="copper_spring",
            secondary_material="steel",
            **ctx.ports,
            load_n_48k=_causal_hold_to_48k(ctx.t_d, ctx.load, ctx.n_samples),
            slip_speed_48k=_causal_hold_to_48k(ctx.t_d, ctx.slip, ctx.n_samples),
            power_w_48k=_causal_hold_to_48k(ctx.t_d, ctx.work, ctx.n_samples),
            events=ctx.events,
            provenance_note="video_aligned_plug_draw_and_unloading_snap",
        ))
    if "spring steel" in ctx.ch_mats_flat:
        ctx.el_evs = _lookup_elastic_release_by_sha(ctx.src_sha, ctx.vid_sha, len(ctx.t_d), ctx.resources.get("elastic_evidence"))
        if not ctx.has_drv_activity and not ctx.el_evs:
            raise SceneFinished(ctx.observation(mechanism_kind="joint_lugre_and_seal", joint_submode="spring_latch", duration_s=ctx.duration_s, n_samples=ctx.n_samples, seed=ctx.seed, verified_non_contact=True))
        ctx.fps_auth = ctx._finite_num(ctx.drv_extra_meta.get("fps")) or ctx._finite_num(ctx.row.get("fps"))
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
                    ctx.events.append(DiscreteStrikeEvent(time_s=ctx.te, energy_j=ctx.ej, event_role="button_click"))
        else:
            measured_latch = [
                DiscreteStrikeEvent(time_s=float(ctx.t_d[i]), energy_j=float(ctx.ee_d[i]), event_role="latch_snap")
                for i in np.flatnonzero(ctx.ee_d > 1.0e-8)
                if 0.0 <= float(ctx.t_d[i]) < ctx.duration_s
            ]
            ctx.events.extend(measured_latch)
        if {"item_support", "item_z", "item_inside", "lifted"} <= ctx.state.keys():
            # First support of a descending item inside the case. Ignore
            # solver contact chatter while an already seated item settles.
            item_mass = ctx.bodies.get("item", {}).get("mass_kg", 0.)
            loaded = (ctx.state["item_support"] > 0) & (ctx.state["item_inside"] > 0)
            for ctx.i in np.flatnonzero(~loaded[:-1] & loaded[1:]) + 1:
                if ctx.state["lifted"][ctx.i] and ctx.state["item_z"][ctx.i] < ctx.state["item_z"][ctx.i-1]:
                    ctx.vz = (ctx.state["item_z"][ctx.i] - ctx.state["item_z"][ctx.i-1])/ctx._local_dt(ctx.t_d, ctx.i)
                    ctx.energy = .5*item_mass*ctx.vz**2
                    if ctx.energy > 0 and ctx.t_d[ctx.i] < ctx.duration_s:
                        ctx.events.append(DiscreteStrikeEvent(float(ctx.t_d[ctx.i]), float(ctx.energy),
                                                          v_impact_m_s=abs(ctx.vz), event_role="item_seat"))
                    break
        # A smooth power maximum is not evidence of an impact. Only
        # a recorded release packet or elastic return can excite the stop.
        watts = np.zeros_like(ctx.t_d)
        travel = np.zeros_like(ctx.t_d)
        angular = np.zeros_like(ctx.t_d)
        if ctx.joints is not None:
            if "lid_speed" in ctx.state:
                hinge_c = ctx.drives.get("lid_hinge", (None, None))[1] or 0.
                angular = np.where(ctx.state["lid_robot"] > 0, ctx.state["lid_speed"], 0.)
                watts = hinge_c*angular**2
            elif "pawl_speed" in ctx.state:
                travel = np.where((ctx.state["barb_force"] > 0) & (ctx.state["snapped"] == 0), ctx.state["pawl_speed"], 0.)
                watts = (ctx.spring_c or 0.)*travel**2
            elif ctx.joints.shape[1] == 1:
                ctx.dt = np.diff(ctx.t_d)
                travel[1:] = np.divide(np.diff(ctx.joints[:, 0]), ctx.dt, out=np.zeros_like(ctx.dt), where=ctx.dt>0)
                watts = (ctx.spring_c or 0.)*travel**2
        travel_work = _causal_hold_to_48k(ctx.t_d, np.minimum(watts, ctx.pw_d), ctx.n_samples)
        raise SceneFinished(ctx.observation(
            mechanism_kind="joint_lugre_and_seal",
            joint_submode="spring_latch",
            duration_s=ctx.duration_s,
            n_samples=ctx.n_samples,
            seed=ctx.seed,
            primary_material="copper_spring",
            secondary_material="steel",
            **ctx.ports,
            power_w_48k=travel_work,
            travel_speed_48k=_causal_hold_to_48k(ctx.t_d, travel, ctx.n_samples),
            angular_speed_48k=_causal_hold_to_48k(ctx.t_d, angular, ctx.n_samples),
            events=sorted(ctx.events, key=lambda event: event.time_s),
            provenance_note=f"spring_steel_detent_{len(ctx.events)}snaps",
        ))
    if not ctx.has_drv_activity:
        raise SceneFinished(ctx.observation(mechanism_kind="joint_lugre_and_seal", joint_submode="hinge", duration_s=ctx.duration_s, n_samples=ctx.n_samples, seed=ctx.seed, verified_non_contact=True))

