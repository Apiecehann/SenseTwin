"""Joint evidence branch: plug extraction and spring latch."""
from __future__ import annotations

import numpy as np

from ...core.observation import DiscreteStrikeEvent
from ..context import SceneFinished
from ..dsp import _causal_hold_to_48k
from ..evidence_index import _lookup_elastic_release_by_sha

_ITEM_KEYS = {"item_support", "item_z", "item_inside", "lifted"}


def _silent_joint(ctx, submode):
    return ctx.observation(
        mechanism_kind="joint_lugre_and_seal",
        joint_submode=submode,
        duration_s=ctx.duration_s,
        n_samples=ctx.n_samples,
        seed=ctx.seed,
        verified_non_contact=True,
    )


def _plug_jaw_loads(ctx):
    """Spring energy, contact load and slip from archived joint channels."""
    if ctx.joints is None:
        return
    if len(ctx.springs) != ctx.joints.shape[1]:
        return
    if "shaft_force" not in ctx.state:
        return
    if "joint_names" in ctx.state:
        ctx.stiffness = np.array(
            [ctx.springs[n][0] for n in ctx.state["joint_names"]]
        )
    elif len({pair[0] for pair in ctx.springs.values()}) == 1:
        ctx.stiffness = next(iter(ctx.springs.values()))[0]
    else:
        raise ValueError(
            "Asymmetric jaws require named joint displacement channels"
        )
    ctx.stored = 0.5 * np.sum(ctx.stiffness * ctx.joints ** 2, axis=1)
    ctx.engaged = ctx.state["shaft_force"] > 0.0
    magnitude = np.sum(ctx.stiffness * abs(ctx.joints), axis=1)
    ctx.load = np.where(ctx.engaged, magnitude, 0.0)
    ctx.slip = np.where(ctx.engaged, ctx.state["plug_speed"], 0.0)
    for ctx.i in np.flatnonzero(ctx.engaged[:-1] & ~ctx.engaged[1:]) + 1:
        released = ctx.stored[ctx.i - 1] - ctx.stored[ctx.i]
        if released > 0 and ctx.t_d[ctx.i] < ctx.duration_s:
            ctx.events.append(
                DiscreteStrikeEvent(
                    float(ctx.t_d[ctx.i]),
                    float(released),
                    event_role="jaw_snap",
                )
            )


def _stage_plug(ctx):
    """Interference plug draw and unloading snap."""
    if not ctx.has_drv_activity and ctx.joints is None:
        raise SceneFinished(_silent_joint(ctx, "interference_plug"))
    ctx.events = []
    ctx.load = np.zeros_like(ctx.t_d)
    ctx.slip = np.zeros_like(ctx.t_d)
    _plug_jaw_loads(ctx)
    ctx.work = np.minimum(ctx.pw_d, ctx.contact_mu * ctx.load * abs(ctx.slip))
    obs = ctx.observation(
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
    )
    raise SceneFinished(obs)


def _spring_fps(ctx):
    fps = ctx._finite_num(ctx.drv_extra_meta.get("fps"))
    if not fps:
        fps = ctx._finite_num(ctx.row.get("fps"))
    if fps is not None and fps > 0.0:
        return fps
    if len(ctx.t_d) > 1 and float(ctx.t_d[1] - ctx.t_d[0]) > 0.0:
        return float(round(1.0 / float(ctx.t_d[1] - ctx.t_d[0])))
    return 30.0


def _spring_events(ctx):
    """Recorded elastic releases, else the measured latch snaps."""
    events = []
    if ctx.el_evs is not None:
        for ctx.e_obj in ctx.el_evs:
            time_s = ctx._finite_num(ctx.e_obj.get("time_s"))
            if time_s is None:
                frame = float(ctx.e_obj["frame"])
                time_s = ctx.t_origin + frame / max(ctx.fps_el, 1.0)
            ctx.te = float(time_s)
            ctx.ej = float(ctx.e_obj.get("energy_j") or 0.0)
            if 0.0 <= ctx.te < ctx.duration_s and ctx.ej > 0.0:
                events.append(
                    DiscreteStrikeEvent(
                        time_s=ctx.te,
                        energy_j=ctx.ej,
                        event_role="button_click",
                    )
                )
        return events
    for i in np.flatnonzero(ctx.ee_d > 1.0e-8):
        time_s = float(ctx.t_d[i])
        if not (0.0 <= time_s < ctx.duration_s):
            continue
        events.append(
            DiscreteStrikeEvent(
                time_s=time_s,
                energy_j=float(ctx.ee_d[i]),
                event_role="latch_snap",
            )
        )
    return events


def _item_seat(ctx, events):
    """First support of a descending item inside the case."""
    if not _ITEM_KEYS <= ctx.state.keys():
        return
    item_mass = ctx.bodies.get("item", {}).get("mass_kg", 0.0)
    loaded = (ctx.state["item_support"] > 0) & (ctx.state["item_inside"] > 0)
    for ctx.i in np.flatnonzero(~loaded[:-1] & loaded[1:]) + 1:
        lifted = ctx.state["lifted"][ctx.i]
        descending = ctx.state["item_z"][ctx.i] < ctx.state["item_z"][ctx.i - 1]
        if not (lifted and descending):
            continue
        dz = ctx.state["item_z"][ctx.i] - ctx.state["item_z"][ctx.i - 1]
        ctx.vz = dz / ctx._local_dt(ctx.t_d, ctx.i)
        ctx.energy = 0.5 * item_mass * ctx.vz ** 2
        if ctx.energy > 0 and ctx.t_d[ctx.i] < ctx.duration_s:
            events.append(
                DiscreteStrikeEvent(
                    float(ctx.t_d[ctx.i]),
                    float(ctx.energy),
                    v_impact_m_s=abs(ctx.vz),
                    event_role="item_seat",
                )
            )
        break


def _spring_travel(ctx):
    """Driven stop work from hinge, pawl or single joint channels."""
    watts = np.zeros_like(ctx.t_d)
    travel = np.zeros_like(ctx.t_d)
    angular = np.zeros_like(ctx.t_d)
    if ctx.joints is None:
        return watts, travel, angular
    if "lid_speed" in ctx.state:
        hinge_c = ctx.drives.get("lid_hinge", (None, None))[1] or 0.0
        moving = ctx.state["lid_robot"] > 0
        angular = np.where(moving, ctx.state["lid_speed"], 0.0)
        watts = hinge_c * angular ** 2
    elif "pawl_speed" in ctx.state:
        moving = (ctx.state["barb_force"] > 0) & (ctx.state["snapped"] == 0)
        travel = np.where(moving, ctx.state["pawl_speed"], 0.0)
        watts = (ctx.spring_c or 0.0) * travel ** 2
    elif ctx.joints.shape[1] == 1:
        ctx.dt = np.diff(ctx.t_d)
        rate = np.divide(
            np.diff(ctx.joints[:, 0]),
            ctx.dt,
            out=np.zeros_like(ctx.dt),
            where=ctx.dt > 0,
        )
        travel[1:] = rate
        watts = (ctx.spring_c or 0.0) * travel ** 2
    return watts, travel, angular


def _stage_spring_latch(ctx):
    """Spring detent latch, with optional item seating."""
    ctx.el_evs = _lookup_elastic_release_by_sha(
        ctx.src_sha,
        ctx.vid_sha,
        len(ctx.t_d),
        ctx.resources.get("elastic_evidence"),
    )
    if not ctx.has_drv_activity and not ctx.el_evs:
        raise SceneFinished(_silent_joint(ctx, "spring_latch"))
    ctx.fps_el = _spring_fps(ctx)
    ctx.t_origin = float(ctx.t_d[0]) if len(ctx.t_d) else 0.0
    ctx.events = _spring_events(ctx)
    _item_seat(ctx, ctx.events)
    watts, travel, angular = _spring_travel(ctx)
    limited = np.minimum(watts, ctx.pw_d)
    work = _causal_hold_to_48k(ctx.t_d, limited, ctx.n_samples)
    obs = ctx.observation(
        mechanism_kind="joint_lugre_and_seal",
        joint_submode="spring_latch",
        duration_s=ctx.duration_s,
        n_samples=ctx.n_samples,
        seed=ctx.seed,
        primary_material="copper_spring",
        secondary_material="steel",
        **ctx.ports,
        power_w_48k=work,
        travel_speed_48k=_causal_hold_to_48k(ctx.t_d, travel, ctx.n_samples),
        angular_speed_48k=_causal_hold_to_48k(ctx.t_d, angular, ctx.n_samples),
        events=sorted(ctx.events, key=lambda event: event.time_s),
        provenance_note=f"spring_steel_detent_{len(ctx.events)}snaps",
    )
    raise SceneFinished(obs)


def _stage_plug_and_finalize(ctx):
    """Render plug extraction and finish the joint observation."""
    if "copper" in ctx.ch_mats_flat or "plug" in ctx.scene_keys:
        _stage_plug(ctx)
    if "spring steel" in ctx.ch_mats_flat:
        _stage_spring_latch(ctx)
    if not ctx.has_drv_activity:
        raise SceneFinished(_silent_joint(ctx, "hinge"))
