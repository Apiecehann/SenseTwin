"""Held receiver loaded segments: coupled matrices and state stepping."""
from __future__ import annotations
import math
import numpy as np
from ...core.constants import RHO_AIR
from .kernels import _state_step


def _loaded_segment(state, origin, audio, left, right, plan, event_specs,
                    forcing_evs, hold_match, stiffness, damping,
                    inv_sqrt_punch, patch_buffers, n, n_modes, sr, omega,
                    readout, quadrature, was_loaded, active_hold_ev):
    """Advance one forced or loaded interval with the linear state step."""
    k, c, port_hold, normal, hold_ev_idx = _loaded_matrices(
        plan, event_specs, hold_match, stiffness, damping, inv_sqrt_punch)
    drive_cols = _drive_columns(event_specs, forcing_evs, inv_sqrt_punch, n)
    drive = np.column_stack(drive_cols)
    step, responses = _state_step(k, c, drive, sr)

    was_loaded, active_hold_ev = _reseat(
        state, origin, normal, port_hold, hold_ev_idx, was_loaded,
        active_hold_ev, inv_sqrt_punch, n, n_modes)
    engaged_r, p_buf = _patch_buffer(
        was_loaded, event_specs, hold_ev_idx, patch_buffers, audio)

    state -= origin
    state = _sample_segment(
        state, audio, left, right, forcing_evs, event_specs, step, responses,
        readout, quadrature, omega, sr, p_buf, port_hold, engaged_r,
        inv_sqrt_punch, k, c, drive)
    state += origin
    return state, origin, was_loaded, active_hold_ev


def _hold_values(hold_match):
    if hold_match is None:
        return 0.0, 0.0, None
    return hold_match


def _add_hold(k, c, plan, event_specs, hold_ev_idx, normal, compliance,
              inv_sqrt_punch):
    h_sp = event_specs[hold_ev_idx]
    port_hold = h_sp["contact_port"]
    relative = np.r_[port_hold, -inv_sqrt_punch]
    outer = np.outer(relative, relative)
    tangent = 1.5*(h_sp["k_hertz"]**2*normal)**(1.0/3.0)
    tangent = 1.0/(1.0/tangent + compliance)
    impedance = math.sqrt(tangent*plan.punch_mass_kg)
    k += tangent*outer
    c[-1, -1] += impedance/plan.punch_mass_kg
    c += h_sp["diss_hc"]*normal*outer
    return port_hold


def _loaded_matrices(plan, event_specs, hold_match, stiffness, damping,
                     inv_sqrt_punch):
    """Build coupled stiffness/damping matrices for an active hold."""
    k, c = stiffness.copy(), damping.copy()
    normal, compliance, hold_ev_idx = _hold_values(hold_match)
    port_hold = None
    if normal > 0.0:
        port_hold = _add_hold(
            k, c, plan, event_specs, hold_ev_idx, normal, compliance,
            inv_sqrt_punch)
    return k, c, port_hold, normal, hold_ev_idx


def _reseat(state, origin, normal, port_hold, hold_ev_idx, was_loaded,
            active_hold_ev, inv_sqrt_punch, n, n_modes):
    """Place the punch at zero extension when a hold begins or changes."""
    if normal > 0.0:
        if _hold_changed(was_loaded, active_hold_ev, hold_ev_idx):
            origin[n-1] = 0.0
            state[n-1] = float(port_hold @ state[:n_modes])/inv_sqrt_punch
            state[2*n-1] = 0.0
    else:
        origin[n-1] = 0.0
    was_loaded = normal > 0.0
    return was_loaded, _active_hold(was_loaded, hold_ev_idx)


def _hold_changed(was_loaded, active_hold_ev, hold_ev_idx):
    return not was_loaded or active_hold_ev != hold_ev_idx


def _active_hold(was_loaded, hold_ev_idx):
    return hold_ev_idx if was_loaded else None


def _patch_buffer(was_loaded, event_specs, hold_ev_idx, buffers, audio):
    if not was_loaded:
        return 0.0, None
    radius = event_specs[hold_ev_idx]["engaged_radius_m"]
    if radius <= 0.0:
        return 0.0, None
    return radius, _patch_for(buffers, radius, audio)


def _patch_for(buffers, radius, audio):
    buffer = buffers.get(radius)
    if buffer is None:
        buffer = np.zeros(len(audio), dtype=float)
        buffers[radius] = buffer
    return buffer


def _forcing_at(j, forcing_evs, event_specs):
    """Current ZOH drives and the acoustic-only bending-front subtraction."""
    values, fronts = [], []
    for index in forcing_evs:
        sp = event_specs[index]
        loc = j - sp["g_start"]
        force, native = sp["force"][loc], sp["native"][loc]
        values.extend((force, native))
        front = _event_front(sp, native)
        if front is not None:
            fronts.append(front)
    return np.asarray(_drive_values(values)), _sum_fronts(fronts)


def _event_front(sp, native):
    if native == 0.0 or not sp["has_fronts"]:
        return None
    return sp["port"]*native


def _drive_values(values):
    return values if values else [0.0]


def _sum_fronts(fronts):
    return np.sum(fronts, axis=0) if fronts else None


def _sample_segment(state, audio, left, right, forcing_evs, event_specs,
                    step, responses, readout, quadrature, omega, sr, p_buf,
                    port_hold, engaged_r, inv_sqrt_punch, k, c, drive):
    """Step the coupled state with exact state-equation derivatives."""
    n = len(state) // 2
    for j in range(left, right):
        values, front_sub = _forcing_at(j, forcing_evs, event_specs)
        forcing = drive @ values
        state = step @ state + responses @ values
        accel = forcing - k @ state[:n] - c @ state[n:]
        phys_accel = accel[:n-1]
        modal_accel = _modal_accel(phys_accel, front_sub)
        audio[j] += (readout @ state[n:2*n-1]
                     + (quadrature/omega) @ modal_accel)
        _store_patch(p_buf, j, accel, phys_accel, port_hold, engaged_r,
                     inv_sqrt_punch)
    return state


def _modal_accel(phys_accel, front_sub):
    return phys_accel if front_sub is None else phys_accel-front_sub


def _store_patch(buffer, index, accel, phys_accel, port_hold, radius,
                 tip_scale):
    if buffer is None:
        return
    tip_accel = accel[-1]*tip_scale
    patch = tip_accel-float(port_hold @ phys_accel)
    buffer[index] = RHO_AIR*radius**2/2.0*patch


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
