"""Contact archive branch: driver window, disc spin and rolling curves."""
from __future__ import annotations

import numpy as np

from ...context import SceneFinished
from ...channels import _sidecar_metadata
from ...contact_meter import _drive_strikes
from ...debounce import causal_debounce_sliding_load
from ...dsp import (
    _causal_hold_to_48k,
    _causal_stream_48k,
    _mute_outside,
)
from ...setup import _non_contact_observation
from ....core.observation import DiscreteStrikeEvent


def _stage_contact_archive(ctx):
    """Open the contact evidence archive."""
    ctx.cz = ctx.files.enter_context(np.load(ctx.contact_npz_path, allow_pickle=True))


def _stage_driver_window(ctx):
    """Mask driver channels to the extraction window."""
    ctx.load = np.maximum(np.nan_to_num(np.asarray(ctx.cz["support_load_n"], dtype=np.float64), nan=0.0), 0.0)
    ctx.raw_slip = np.nan_to_num(np.asarray(ctx.cz["slip_speed_m_s"], dtype=np.float64))
    ctx.slip_v = np.abs(ctx.raw_slip)
    if len(ctx.load) == 0 or len(ctx.slip_v) != len(ctx.load):
        raise ValueError(f"Invalid contact sidecar lengths: load={len(ctx.load)}, slip={len(ctx.slip_v)}")
    ctx.t_c = ctx._sidecar_times(ctx.cz, len(ctx.load), 60.0, "Contact")
    contact_meta = _sidecar_metadata(ctx.cz)
    ctx.desc = contact_meta.get("description", {})
    ctx.curved_radius = ctx.desc.get("geometry", {}).get("bowl_radius")
    if "table_peak_load_n" in ctx.cz:
        ctx.load = np.maximum(0., np.asarray(ctx.cz["table_peak_load_n"], dtype=float))
    ctx.rot_v = (
        np.maximum(np.nan_to_num(np.asarray(ctx.cz["rotational_surface_speed_m_s"], dtype=np.float64), nan=0.0), 0.0)
        if "rotational_surface_speed_m_s" in ctx.cz.files and len(ctx.cz["rotational_surface_speed_m_s"]) == len(ctx.load)
        else np.zeros_like(ctx.load)
    )
    ctx.trav_v = (
        np.maximum(np.nan_to_num(np.asarray(ctx.cz["traversal_speed_m_s"], dtype=np.float64), nan=0.0), 0.0)
        if "traversal_speed_m_s" in ctx.cz.files and len(ctx.cz["traversal_speed_m_s"]) == len(ctx.load)
        else np.zeros_like(ctx.load)
    )
    ctx.has_bstate = False
    ctx.b_state = None
    ctx.vx = ctx.vy = ctx.vz = np.zeros_like(ctx.load)
    ctx.vxy = ctx.trav_v.copy()
    if "body_state" in ctx.cz.files:
        cand_bs = np.asarray(ctx.cz["body_state"], dtype=np.float64)
        if cand_bs.ndim == 2 and cand_bs.shape[0] == len(ctx.load) and cand_bs.shape[1] >= 10:
            ctx.has_bstate = True
            ctx.b_state = cand_bs
            ctx.vx, ctx.vy, ctx.vz = ctx.b_state[:, 7], ctx.b_state[:, 8], ctx.b_state[:, 9]
            ctx.vxy = np.hypot(ctx.vx, ctx.vy)
    ctx.ang_w = (
        np.maximum(np.nan_to_num(np.asarray(ctx.cz["angular_speed_rad_s"], dtype=np.float64), nan=0.0), 0.0)
        if "angular_speed_rad_s" in ctx.cz.files and len(ctx.cz["angular_speed_rad_s"]) == len(ctx.load)
        else np.zeros_like(ctx.load)
    )
    ctx.gap_arr = (
        np.asarray(ctx.cz["contact_gap_m"], dtype=np.float64)
        if "contact_gap_m" in ctx.cz.files and len(ctx.cz["contact_gap_m"]) == len(ctx.load)
        else None
    )
    ctx.in_win_c = (ctx.t_c >= 0.0) & (ctx.t_c < ctx.duration_s)
    ctx.spin_active_c = np.zeros(len(ctx.load), dtype=bool)
    ctx.torsional_face = np.zeros(len(ctx.load), dtype=bool)
    ctx.axial_rot_v = np.zeros_like(ctx.load)
    face_point = ctx.desc.get("geometry", {}).get("local_point")
    centered_face = isinstance(face_point, list) and face_point[:2] == [0., 0.]
    if "slide" in ctx.ch_kinds and ("wood" in ctx.ch_mats_flat or centered_face):
        # Strictly causal running torsional-vs-translational comparison (never peeks at future frames!).
        ctx.axial = np.abs(ctx.b_state[:, 12]) if (ctx.has_bstate and ctx.b_state.shape[1] >= 13) else ctx.ang_w
        arm = min(ctx.specimen_dims[:2]) / 2.0 if ctx.specimen_dims else (ctx.spec_radius_m or 0.03)
        ctx.axial_rot_v = ctx.axial * arm
        w_m = ctx.in_win_c & (ctx.load > 0.02)
        cum_rot = np.cumsum(np.where(w_m, ctx.axial_rot_v * ctx.load, 0.0))
        cum_lin = np.cumsum(np.where(w_m, np.maximum(ctx.trav_v, ctx.vxy) * ctx.load, 0.0))
        ctx.torsional_face = ctx.in_win_c & (cum_rot > cum_lin)
        ctx.spin_active_c = ctx.torsional_face & (ctx.axial_rot_v > 0.002)
    ctx.spin_contact = bool(np.any(ctx.spin_active_c))
    ctx.is_disc_spin = ("disc rim" in ctx.ch_mats_flat) or ("disc" in ctx.scene_keys)


def _disc_has_power(ctx) -> bool:
    """Any metered work inside the causal window."""
    window = (ctx.t_d >= 0.0) & (ctx.t_d < ctx.duration_s)
    return bool(np.any(ctx.pw_d[window] > 1.0e-8))


def _disc_silent(ctx, drive_events) -> bool:
    """No contact sample, no drive packet and no metered work."""
    quiet = not ctx.nz_c and not drive_events
    return quiet and not _disc_has_power(ctx)


def _disc_power(ctx):
    """Metered power of the spin, empty when the drive has no meter."""
    if ctx.has_pw_meter:
        return _causal_hold_to_48k(ctx.t_d, ctx.pw_d, ctx.n_samples)
    return np.zeros(0, dtype=np.float64)


def _rim_approach(ctx, k, at, first_touch, last_t_ev) -> bool:
    """Rim contact re-approaches, separated by at least one rim period."""
    if first_touch:
        return True
    dv_z = float(ctx.vz[k] - ctx.vz[k - 1])
    if not (float(ctx.vz[k - 1]) < -0.02 and dv_z > 0.055):
        return False
    period = max(0.038, 0.45/max(float(ctx.ang_w[k]), 2.0))
    return at - last_t_ev > period


def _rim_strike(ctx, k, at, first_touch, last_t_ev, drive_events):
    """Causal rim packet at one contact sample, if the rim re-approaches."""
    if k == 0 or not _rim_approach(ctx, k, at, first_touch, last_t_ev):
        return None
    if any(abs(e.time_s - at) < 0.03 for e in drive_events):
        return None
    return _rim_packet(ctx, k, at)


def _rim_packet(ctx, k, at):
    """Rim velocity and the share of the approach it converts to sound."""
    dv_z = float(ctx.vz[k] - ctx.vz[k - 1])
    v_eff = max(abs(dv_z), abs(float(ctx.vz[k - 1])))
    energy = 0.35*0.5*ctx.mass_kg*(v_eff ** 2)
    if energy <= 1.0e-9:
        return None
    return DiscreteStrikeEvent(time_s=at, energy_j=energy,
                               v_impact_m_s=v_eff, event_role="primary")


def _disc_rim_events(ctx, in_c, drive_events) -> None:
    """Rim strikes from the first touch and from later approach turns."""
    last_t_ev = -1.0
    seen = False
    for k in np.flatnonzero(in_c):
        at = float(ctx.t_c[k])
        first_touch = not seen and ctx.load[k] > 0.4
        seen = True
        event = _rim_strike(ctx, k, at, first_touch, last_t_ev, drive_events)
        if event is not None:
            ctx.events.append(event)
            last_t_ev = event.time_s


def _disc_streams(ctx, r_disc) -> None:
    """Debounced contact streams referred to the 48 kHz clip."""
    deb_ld, ctx._ = causal_debounce_sliding_load(
        ctx.t_c, ctx.load, np.maximum(ctx.rot_v, 0.01*(ctx.ang_w > 1.5)),
        ctx.gap_arr, hold_tau_s=0.08)
    live = (_causal_hold_to_48k(
        ctx.t_c, (deb_ld > 0.02).astype(np.float64), ctx.n_samples) > 0.5)
    ctx.load_48k = _causal_stream_48k(ctx.t_c, deb_ld, ctx.n_samples, 0.006)
    travel = np.maximum(ctx.rot_v, 0.012*ctx.ang_w*r_disc)
    ctx.trav_48k = _causal_stream_48k(ctx.t_c, travel, ctx.n_samples, 0.006)
    ctx.ang_48k = _causal_stream_48k(ctx.t_c, ctx.ang_w, ctx.n_samples, 0.010)
    for stream in (ctx.load_48k, ctx.trav_48k, ctx.ang_48k):
        _mute_outside(stream, live)


def _disc_thickness(ctx) -> float:
    """Authored disc gauge, else the specimen spawn height, else 6 mm."""
    spawn = ctx.cfg_doc.get("scene", {}).get("specimen", {}).get("spawn", {})
    return float(ctx.proto.get("disc_thickness_m")
                 or spawn.get("height", 0.006))


def _disc_observation(ctx, r_disc, power):
    """Observation of the rim precession mechanism."""
    return ctx.observation(
        mechanism_kind="heavy_disc_precession",
        duration_s=ctx.duration_s,
        n_samples=ctx.n_samples,
        seed=ctx.seed,
        primary_material="copper_spring",
        secondary_material="hardwood",
        mass_kg=ctx.mass_kg,
        rolling_radius_m=r_disc,
        disc_thickness_m=_disc_thickness(ctx),
        load_n_48k=ctx.load_48k,
        travel_speed_48k=ctx.trav_48k,
        angular_speed_48k=ctx.ang_48k,
        power_w_48k=power,
        events=ctx.events,
        provenance_note="disc_precession_rim_contact",
    )


def _stage_disc_spin(ctx):
    """Resolve the heavy precessing disc spin channel."""
    if not ctx.is_disc_spin:
        return
    r_disc = (ctx.spec_radius_m
              if (ctx.spec_radius_m and ctx.spec_radius_m > 0) else 0.038)
    in_c = ctx.in_win_c & (ctx.load > 0.05)
    drive_events = _drive_strikes(ctx, "primary")
    ctx.nz_c = np.flatnonzero(in_c)
    if _disc_silent(ctx, drive_events):
        raise SceneFinished(_non_contact_observation(
            ctx, "heavy_disc_precession"))
    ctx.events: list[DiscreteStrikeEvent] = list(drive_events)
    _disc_rim_events(ctx, in_c, drive_events)
    _disc_streams(ctx, r_disc)
    raise SceneFinished(_disc_observation(ctx, r_disc, _disc_power(ctx)))


def _stage_rolling_curves(ctx):
    """Resolve curved track, ramp and bowl rolling kinematics."""
    loaded_win = ctx.in_win_c & (ctx.load > 0.02)
    ctx.is_rolling = ("roll" in ctx.ch_kinds) or ("slide" not in ctx.ch_kinds and not ctx.spin_contact and bool(np.any(loaded_win)) and (
        float(np.percentile(ctx.rot_v[loaded_win], 75)) > 1.2 * float(np.percentile(ctx.slip_v[loaded_win], 75))
    ))
    ctx.drv_roll_events: list[DiscreteStrikeEvent] = _drive_strikes(
        ctx, "target_hit")

