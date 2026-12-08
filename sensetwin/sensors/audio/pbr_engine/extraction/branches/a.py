"""Contact evidence branch: driver window and rolling families."""
from __future__ import annotations

import numpy as np

from ..context import SceneFinished
from ..channels import _sidecar_metadata
from ..debounce import causal_debounce_sliding_load
from ..dsp import _causal_hold_to_48k, _causal_one_pole_lp
from ...core.observation import DiscreteStrikeEvent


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


def _stage_disc_spin(ctx):
    """Resolve the heavy precessing disc spin channel."""
    if ctx.is_disc_spin:
        r_disc = ctx.spec_radius_m if (ctx.spec_radius_m and ctx.spec_radius_m > 0) else 0.038
        in_c = ctx.in_win_c & (ctx.load > 0.05)
        drv_disc_evs = [
            DiscreteStrikeEvent(time_s=float(ctx.t_d[i]), energy_j=float(ctx.ee_d[i]), event_role="primary")
            for i in np.flatnonzero(ctx.ee_d > 1.0e-8)
            if 0.0 <= float(ctx.t_d[i]) < ctx.duration_s
        ]
        has_disc_pw = bool(np.any(ctx.pw_d[(ctx.t_d >= 0.0) & (ctx.t_d < ctx.duration_s)] > 1.0e-8))
        ctx.nz_c = np.flatnonzero(in_c)
        if len(ctx.nz_c) == 0 and not drv_disc_evs and not has_disc_pw:
            raise SceneFinished(ctx.observation(
                mechanism_kind="heavy_disc_precession",
                duration_s=ctx.duration_s,
                n_samples=ctx.n_samples,
                seed=ctx.seed,
                verified_non_contact=True,
            ))
        ctx.events: list[DiscreteStrikeEvent] = list(drv_disc_evs)
        last_t_ev = -1.0
        seen_disc_contact = False
        for ctx.k in range(len(ctx.t_c)):
            ctx.tk = float(ctx.t_c[ctx.k])
            if ctx.tk < 0.0 or ctx.tk >= ctx.duration_s:
                continue
            if not in_c[ctx.k]:
                continue
            first_touch = (not seen_disc_contact) and ctx.load[ctx.k] > 0.4
            seen_disc_contact = True
            if ctx.k == 0:
                continue
            dv_z = float(ctx.vz[ctx.k] - ctx.vz[ctx.k - 1])
            approaching = float(ctx.vz[ctx.k - 1]) < -0.02 and dv_z > 0.055
            if first_touch or (approaching and (ctx.tk - last_t_ev) > max(0.038, 0.45 / max(float(ctx.ang_w[ctx.k]), 2.0))):
                if not any(abs(e.time_s - ctx.tk) < 0.03 for e in drv_disc_evs):
                    v_eff = max(abs(dv_z), abs(float(ctx.vz[ctx.k - 1])))
                    e_rim = 0.35 * 0.5 * ctx.mass_kg * (v_eff ** 2)
                    if e_rim > 1.0e-9:
                        ctx.events.append(
                            DiscreteStrikeEvent(
                                time_s=ctx.tk,
                                energy_j=e_rim,
                                v_impact_m_s=v_eff,
                                event_role="primary",
                            )
                        )
                        last_t_ev = ctx.tk

        deb_ld, ctx._ = causal_debounce_sliding_load(
            ctx.t_c, ctx.load, np.maximum(ctx.rot_v, 0.01 * (ctx.ang_w > 1.5)), ctx.gap_arr, hold_tau_s=0.08
        )
        act_disc_48k = _causal_hold_to_48k(ctx.t_c, (deb_ld > 0.02).astype(np.float64), ctx.n_samples) > 0.5
        ctx.load_48k = _causal_one_pole_lp(_causal_hold_to_48k(ctx.t_c, deb_ld, ctx.n_samples), 0.006)
        ctx.trav_48k = _causal_one_pole_lp(_causal_hold_to_48k(ctx.t_c, np.maximum(ctx.rot_v, 0.012 * ctx.ang_w * r_disc), ctx.n_samples), 0.006)
        ctx.ang_48k = _causal_one_pole_lp(_causal_hold_to_48k(ctx.t_c, ctx.ang_w, ctx.n_samples), 0.010)
        ctx.load_48k[~act_disc_48k] = 0.0
        ctx.trav_48k[~act_disc_48k] = 0.0
        ctx.ang_48k[~act_disc_48k] = 0.0
        disc_pw_48k = _causal_hold_to_48k(ctx.t_d, ctx.pw_d, ctx.n_samples) if ctx.has_pw_meter else np.zeros(0, dtype=np.float64)
        raise SceneFinished(ctx.observation(
            mechanism_kind="heavy_disc_precession",
            duration_s=ctx.duration_s,
            n_samples=ctx.n_samples,
            seed=ctx.seed,
            primary_material="copper_spring",
            secondary_material="hardwood",
            mass_kg=ctx.mass_kg,
            rolling_radius_m=r_disc,
            disc_thickness_m=float(
                ctx.proto.get("disc_thickness_m")
                or ctx.cfg_doc.get("scene", {}).get("specimen", {}).get("spawn", {}).get("height", 0.006)
            ),
            load_n_48k=ctx.load_48k,
            travel_speed_48k=ctx.trav_48k,
            angular_speed_48k=ctx.ang_48k,
            power_w_48k=disc_pw_48k,
            events=ctx.events,
            provenance_note="disc_precession_rim_contact",
        ))


def _stage_rolling_curves(ctx):
    """Resolve curved track, ramp and bowl rolling kinematics."""
    loaded_win = ctx.in_win_c & (ctx.load > 0.02)
    ctx.is_rolling = ("roll" in ctx.ch_kinds) or ("slide" not in ctx.ch_kinds and not ctx.spin_contact and bool(np.any(loaded_win)) and (
        float(np.percentile(ctx.rot_v[loaded_win], 75)) > 1.2 * float(np.percentile(ctx.slip_v[loaded_win], 75))
    ))
    ctx.drv_roll_events: list[DiscreteStrikeEvent] = [
        DiscreteStrikeEvent(
            time_s=float(ctx.t_d[i]),
            energy_j=float(ctx.ee_d[i]),
            event_role="target_hit",
        )
        for i in np.flatnonzero(ctx.ee_d > 1.0e-8)
        if 0.0 <= float(ctx.t_d[i]) < ctx.duration_s
    ]

