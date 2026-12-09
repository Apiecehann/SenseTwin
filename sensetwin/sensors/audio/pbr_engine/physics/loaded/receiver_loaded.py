"""Held receiver loaded segments: coupled matrices and state stepping."""
from __future__ import annotations
import math
import numpy as np
from ...core.constants import RHO_AIR
from .kernels import _state_step


def _loaded_segment(state, origin, audio, left, right, plan, event_specs, forcing_evs,
                    hold_match, stiffness, damping, inv_sqrt_punch, patch_buffers,
                    n, n_modes, sr, omega, readout, quadrature, was_loaded, active_hold_ev):
    """Advance one forced or loaded interval with the coupled linear state step."""
    k, c, port_hold, normal, hold_ev_idx = _loaded_matrices(
        plan, event_specs, hold_match, stiffness, damping, inv_sqrt_punch)
    drive_cols = _drive_columns(event_specs, forcing_evs, inv_sqrt_punch, n)
    step, responses = _state_step(k, c, np.column_stack(drive_cols), sr)
    resp_rows = responses.T

    # Smooth re-seating onto the CURRENT vibrating slab displacement with exact zero spring extension:
    # relative_hold @ (state[:n] - origin[:n]) == port_hold @ q_board - inv_sqrt_punch * q_tip == 0!
    if normal > 0.0 and (not was_loaded or active_hold_ev != hold_ev_idx):
        origin[n - 1] = 0.0
        state[n - 1] = float(port_hold @ state[:n_modes]) / inv_sqrt_punch
        state[2 * n - 1] = 0.0
    if normal <= 0.0:
        origin[n - 1] = 0.0
    was_loaded = normal > 0.0
    active_hold_ev = hold_ev_idx if was_loaded else None

    engaged_r = event_specs[hold_ev_idx]["engaged_radius_m"] if was_loaded else 0.0
    p_buf = None
    if was_loaded and engaged_r > 0.0:
        p_buf = patch_buffers.get(engaged_r)
        if p_buf is None:
            p_buf = np.zeros(len(audio), dtype=float)
            patch_buffers[engaged_r] = p_buf

    state -= origin
    state = _sample_segment(state, audio, left, right, forcing_evs, event_specs, step, resp_rows,
                            readout, quadrature, omega, sr, p_buf, port_hold, engaged_r, inv_sqrt_punch)
    state += origin
    return state, origin, was_loaded, active_hold_ev


def _loaded_matrices(plan, event_specs, hold_match, stiffness, damping, inv_sqrt_punch):
    """Build coupled stiffness/damping matrices for an active hold."""
    k = stiffness.copy()
    c = damping.copy()
    port_hold = None
    normal = hold_match[0] if hold_match is not None else 0.0
    compliance = hold_match[1] if hold_match is not None else 0.0
    hold_ev_idx = hold_match[2] if hold_match is not None else None
    if normal > 0.0:
        h_sp = event_specs[hold_ev_idx]
        port_hold = h_sp["contact_port"]
        relative_hold = np.r_[port_hold, -inv_sqrt_punch]
        relative_outer = np.outer(relative_hold, relative_hold)
        tangent = 1.5 * (h_sp["k_hertz"] ** 2 * normal) ** (1.0 / 3.0)
        tangent = 1.0 / (1.0 / tangent + compliance)
        z_imp = math.sqrt(tangent * plan.punch_mass_kg)
        k += tangent * relative_outer
        c[-1, -1] += z_imp / plan.punch_mass_kg
        c += h_sp["diss_hc"] * normal * relative_outer
    return k, c, port_hold, normal, hold_ev_idx


def _sample_segment(state, audio, left, right, forcing_evs, event_specs, step, resp_rows,
                    readout, quadrature, omega, sr, p_buf, port_hold, engaged_r, inv_sqrt_punch):
    """Step the coupled state sample by sample inside one interval."""
    n = len(state) // 2
    for j in range(left, right):
        previous_velocity = state[n:2 * n - 1].copy()
        tip_velocity = float(state[2 * n - 1])
        state = step @ state
        front_sub = None
        for k_e, idx in enumerate(forcing_evs):
            sp = event_specs[idx]
            loc = j - sp["g_start"]
            f_val = sp["force"][loc]
            if f_val != 0.0:
                state += resp_rows[2 * k_e] * f_val
            nf_val = sp["native"][loc]
            if nf_val != 0.0:
                state += resp_rows[2 * k_e + 1] * nf_val
                if sp["has_fronts"]:
                    if front_sub is None:
                        front_sub = sp["port"] * nf_val
                    else:
                        front_sub = front_sub + sp["port"] * nf_val
        # Physical board modal acceleration (NEVER mutated by acoustic front subtraction).
        phys_accel = (state[n:2 * n - 1] - previous_velocity) * sr
        modal_accel = phys_accel if front_sub is None else (phys_accel - front_sub)
        audio[j] += (
            readout @ state[n:2 * n - 1]
            + (quadrature / omega) @ modal_accel
        )
        if p_buf is not None:
            tip_accel = (float(state[2 * n - 1]) - tip_velocity) * sr * inv_sqrt_punch
            p_buf[j] = RHO_AIR * (engaged_r ** 2) / 2.0 * (tip_accel - float(port_hold @ phys_accel))
    return state


def _drive_columns(event_specs, forcing_evs, inv_sqrt_punch, n):
    """Build board and punch drive columns for the active forcing events."""
    drive_cols = []
    for idx in forcing_evs:
        sp = event_specs[idx]
        drv_b = np.r_[sp["port"], 0.0]
        drv_t = np.zeros(n, dtype=float)
        drv_t[-1] = -inv_sqrt_punch
        drive_cols.append(drv_b)
        drive_cols.append(drv_t)
    if not drive_cols:
        drive_cols.append(np.zeros(n, dtype=float))
    return drive_cols
