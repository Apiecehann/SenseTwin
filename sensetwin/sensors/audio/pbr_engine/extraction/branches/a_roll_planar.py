"""Contact evidence branch: rail-guided planar roll kinematics."""
from __future__ import annotations

import json
import math
import numpy as np

from ..contact_meter import _contact_live, _contact_streams
from ..contact_meter import _release_contact_work
from ..context import SceneFinished
from ..debounce import causal_debounce_sliding_load
from ..dsp import _causal_hold_to_48k
from ..setup import _non_contact_observation
from ...core.observation import DiscreteStrikeEvent


def _roll_has_power(ctx) -> bool:
    """Any metered work inside the causal window."""
    window = (ctx.t_d >= 0.0) & (ctx.t_d < ctx.duration_s)
    return bool(np.any(ctx.pw_d[window] > 1.0e-8))


def _roll_landing_sample(ctx, loaded):
    """First unbridged loaded sample after a downward approach."""
    if not np.any(loaded):
        return None
    first = int(np.flatnonzero(loaded)[0])
    if first < 1 or ctx.bridged[first] or not ctx.has_bstate:
        return None
    return first if float(ctx.vz[first - 1]) < -0.05 else None


def _roll_landing_event(ctx, loaded) -> None:
    """A landing after the loaded ramp is counted once."""
    first = _roll_landing_sample(ctx, loaded)
    if first is None:
        return
    at = float(ctx.t_c[first])
    if any(abs(e.time_s - at) < 0.05 for e in ctx.drv_roll_events):
        return
    vn = abs(float(ctx.vz[first - 1]))
    ctx.events.append(DiscreteStrikeEvent(
        time_s=at, energy_j=max(0.5*ctx.mass_kg*vn*vn, 5e-5),
        v_impact_m_s=vn))


def _roll_streams(ctx, active, speed) -> None:
    """48 kHz load, travel and slip streams of the debounced roll."""
    ctx.load_48k, ctx.trav_48k, ctx.slip_48k = _contact_streams(
        ctx.t_c, ctx.n_samples, ctx.deb_load*active, speed*active,
        ctx.slip_v*active, active, 0.008)


def _roll_metered(ctx) -> bool:
    """True when the drive meter reports usable power for this clip."""
    source = ctx.meter.get("power_source")
    if not ctx.has_pw_meter or source == "none":
        return False
    return source is not None or bool(np.any(ctx.pw_d > 0.0))


def _roll_single_patch(ctx) -> bool:
    """A sphere keeps one Hertz patch; a profiled roller swaps features."""
    sphere = (ctx.bodies.get("specimen", {}).get("shape") == "solid_sphere"
              or ctx.desc.get("geometry", {}).get("radius"))
    return bool(sphere and ctx.gap_arr is not None
                and ctx.desc.get("sliding_work_proxy"))


def _roll_power(ctx, active):
    """Metered rolling work, else an empty channel when nothing is metered."""
    ctx.meter = (json.loads(str(ctx.drv["events_json"].item()))
                 if "events_json" in ctx.drv.files else {})
    if not _roll_metered(ctx):
        return np.empty(0)
    ctx.raw_pw_48k = _causal_hold_to_48k(ctx.t_d, ctx.pw_d, ctx.n_samples)
    live = _contact_live(ctx.t_c, active, ctx.n_samples)
    if _roll_single_patch(ctx):
        return _release_contact_work(ctx.raw_pw_48k, live, .14)
    return ctx.raw_pw_48k*live


def _roll_is_metal(ctx) -> bool:
    return "metal" in ctx.ch_mats_flat or "steel" in ctx.ch_mats_flat


def _spawn_record(ctx, name):
    """Spawn record of one scene body, empty when the document omits it."""
    scene = ctx.cfg_doc.get("scene", {}).get(name) or {}
    return scene.get("spawn") or {}


def _roll_target(ctx, target, primary):
    """The rolling surface and the struck body are independent interfaces."""
    ctx.density = ctx.mass_kg/(4.0*math.pi*(ctx.r_ball**3)/3.0)
    if abs(ctx.density/2700.0 - 1.0) < 0.15:
        primary = "aluminum"
    fields = dict(
        primary_shape="solid_sphere",
        primary_dims_m=(ctx.r_ball,)*3,
        secondary_shape="solid_block",
        secondary_dims_m=tuple(target["size"]),
        target_mass_kg=target["mass_props"]["mass"],
        separate_slide_surface=True,
        slide_dims_m=ctx.support_dims,
        slide_surface_material="hardwood",
    )
    return primary, fields


def _roll_layup(ctx):
    """Primary material and geometry fields of the rolling specimen."""
    primary = "steel" if _roll_is_metal(ctx) else "wood_medium"
    fields = {"bowl_curvature_m": ctx.curved_radius}
    spawn = _spawn_record(ctx, "specimen")
    if spawn.get("radius") and spawn.get("height"):
        fields.update(primary_shape="solid_cylinder",
                      primary_dims_m=(ctx.r_ball, spawn["height"], ctx.r_ball),
                      primary_radius_m=ctx.r_ball)
    target = _spawn_record(ctx, "target")
    if target.get("size") and (target.get("mass_props") or {}).get("mass"):
        return _roll_target(ctx, target, primary)
    return primary, fields


def _stage_slide_kinematics(ctx):
    """Resolve rail-guided slide kinematics and slip speed."""
    if not ctx.is_rolling:
        return
    ctx.r_ball = (ctx.spec_radius_m
                  if (ctx.spec_radius_m and ctx.spec_radius_m > 0) else 0.035)
    speed = np.maximum(ctx.rot_v, np.maximum(
        ctx.trav_v, ctx.vxy*(ctx.ang_w > 0.5)))
    ctx.deb_load, ctx.bridged = causal_debounce_sliding_load(
        ctx.t_c, ctx.load, speed, ctx.gap_arr, gap_tol_m=0.0018,
        liftoff_gap_m=0.0025, hold_tau_s=0.14)
    loaded = ctx.in_win_c & (ctx.deb_load > 0.03)
    active = loaded & ((speed > 0.004) | (ctx.slip_v > 0.004))
    ctx.events = list(ctx.drv_roll_events)
    _roll_landing_event(ctx, loaded)
    if not (np.any(active) or ctx.events or _roll_has_power(ctx)):
        raise SceneFinished(_non_contact_observation(
            ctx, "solid_sphere_roll_collide"))
    _roll_streams(ctx, active, speed)
    primary, fields = _roll_layup(ctx)
    raise SceneFinished(ctx.observation(
        **fields,
        mechanism_kind="solid_sphere_roll_collide",
        duration_s=ctx.duration_s,
        n_samples=ctx.n_samples,
        seed=ctx.seed,
        primary_material=primary,
        secondary_material="hardwood",
        support_dims_m=ctx.support_dims,
        table_dims_m=ctx.table_dims,
        contact_mu=ctx.contact_mu,
        contact_kd=ctx.contact_kd,
        mass_kg=ctx.mass_kg,
        rolling_radius_m=ctx.r_ball,
        support_length_m=ctx.support_length_m,
        load_n_48k=ctx.load_48k,
        travel_speed_48k=ctx.trav_48k,
        slip_speed_48k=ctx.slip_48k,
        power_w_48k=_roll_power(ctx, active),
        events=ctx.events,
        provenance_note=f"gap_debounced_planar_roll_{primary}",
    ))
