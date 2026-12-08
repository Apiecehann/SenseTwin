"""Held receiver preparation: event windows and free-vibration segments."""
from __future__ import annotations
import math
import numpy as np
from .kernels import _reconstruct_residual_pulse, _disk_delay_kernel


def _receiver_event_windows(plan, pulses, sr, total_len, bank, inv_sqrt_m):
    """Build chronological force windows and hold intervals."""
    event_specs = []
    hold_spans = []  # (start_s, end_s, normal_n, compliance, event_idx)
    raw_breaks = {0, total_len}
    for i, (contact, native_force) in enumerate(zip(plan.contacts, pulses)):
        start = int(contact.time_s * sr)
        if start >= total_len:
            continue
        nf_raw = np.asarray(native_force, dtype=float)
        # Trim trailing zero-padding from shared pulse_stride so later contacts' buffer
        # sizes never alter this event's active forcing window!
        nz_nf = np.flatnonzero(nf_raw != 0.0)
        nf = nf_raw[: int(nz_nf[-1]) + 1] if len(nz_nf) else nf_raw[:0]
        shape = contact.slab_contact_shape
        contact_port = (shape if shape is not None else bank.per_event_pickup_gains[i])*inv_sqrt_m
        # A punch held at onset supplies external work at the measured force
        # port. A separated punch has only its incident kinetic work available.
        held_at_onset = contact.measured_load and any(
            start_s <= 0 < start_s + duration and force > 0
            for start_s, duration, force, _ in contact.load_intervals)
        port = contact_port if held_at_onset else bank.per_event_pickup_gains[i]*inv_sqrt_m
        # Determine full local length needed by native pulse and measured residual.
        res_begin = 48 + round(contact.law.tau_c_s * sr)
        res_pulse = np.zeros(0, dtype=float)
        if contact.measured_load:
            impulse, duration, peak_f = contact.measured_load
            extra = max(0.0, float(impulse) - float(nf.sum()) / sr)
            width = float(duration) - float(contact.law.tau_c_s)
            if extra > 0.0 and width > 0.0:
                res_pulse = _reconstruct_residual_pulse(extra, width, float(peak_f), sr)
        local_end = max(len(nf), res_begin + len(res_pulse) if len(res_pulse) else 0)
        # Clip event forcing cleanly to [0, total_len).
        g_start = max(0, start)
        g_end = min(total_len, start + local_end)
        ev_idx = len(event_specs)
        if g_end > g_start:
            ev_force = np.zeros(g_end - g_start, dtype=float)
            ev_native = np.zeros(g_end - g_start, dtype=float)
            # Place native pulse
            nf_lo = max(0, g_start - start)
            nf_hi = min(len(nf), g_end - start)
            if nf_hi > nf_lo:
                dst_lo = (start + nf_lo) - g_start
                dst_hi = dst_lo + (nf_hi - nf_lo)
                ev_force[dst_lo:dst_hi] += nf[nf_lo:nf_hi]
                ev_native[dst_lo:dst_hi] = nf[nf_lo:nf_hi]
            # Place residual slow push
            if len(res_pulse):
                r_g0 = start + res_begin
                r_g1 = r_g0 + len(res_pulse)
                ov_lo = max(g_start, r_g0)
                ov_hi = min(g_end, r_g1)
                if ov_hi > ov_lo:
                    ev_force[ov_lo - g_start:ov_hi - g_start] += res_pulse[ov_lo - r_g0:ov_hi - r_g0]
            raw_breaks.add(g_start)
            raw_breaks.add(g_end)
        else:
            ev_force = np.zeros(0, dtype=float)
            ev_native = np.zeros(0, dtype=float)
            g_start = g_end = 0
        event_specs.append(_event_spec(contact, g_start, g_end, ev_force, ev_native, port, contact_port))
        for t_h, d_h, p_h, comp_h in contact.load_intervals:
            h_a = max(0, min(total_len, start + 48 + round(float(t_h) * sr)))
            h_b = max(0, min(total_len, start + 48 + round(float(t_h + d_h) * sr)))
            if h_b > h_a and p_h > 0.0:
                hold_spans.append((h_a, h_b, float(contact.time_s), float(p_h), float(comp_h), ev_idx))
                raw_breaks.add(h_a)
                raw_breaks.add(h_b)
    hold_spans.sort(key=lambda h: (h[0], h[1], h[2], h[3], h[4]))
    breaks = sorted(b for b in raw_breaks if 0 <= b <= total_len)
    return event_specs, hold_spans, breaks


def _event_spec(contact, g_start, g_end, force, native, port, contact_port):
    """Package one event's forcing window and readout ports."""
    return {
        "g_start": g_start,
        "g_end": g_end,
        "force": force,
        "native": native,
        "port": port,
        "contact_port": contact_port,
        "has_fronts": bool(contact.panel_fronts),
        "k_hertz": contact.law.k_hertz,
        "diss_hc": contact.law.diss_hc,
        "engaged_radius_m": float(contact.engaged_radius_m),
    }


def _free_segment(state, origin, audio, left, right, omega, gamma, readout, quadrature, sr):
    """Advance unforced, unloaded modes with an exact analytical solution."""
    n_modes = len(omega)
    n = n_modes + 1
    origin[n - 1] = 0.0
    state[n - 1] = 0.0
    state[2 * n - 1] = 0.0
    q_b = state[:n_modes]
    v_b = state[n:2 * n - 1]
    if not (np.any(q_b) or np.any(v_b)):
        return
    seg_len = right - left
    t = (1.0 + np.arange(seg_len, dtype=float)) / sr
    for m_i in range(n_modes):
        x0 = q_b[m_i]
        v0 = v_b[m_i]
        if x0 == 0.0 and v0 == 0.0:
            continue
        w = omega[m_i]
        g = gamma[m_i]
        h = readout[m_i]
        qi = quadrature[m_i]
        cosine = -2.0 * g * v0 - (w * w + g * g) * x0
        sine = (-g * cosine - (w * w + g * g) * v0) / w
        exp_gt = np.exp(-g * t)
        cos_wt = np.cos(w * t)
        sin_wt = np.sin(w * t)
        wave = (cosine * cos_wt + sine * sin_wt) / w
        vel_t = v0 * cos_wt - (g * v0 + (w * w + g * g) * x0) / w * sin_wt
        audio[left:right] += exp_gt * (h * wave - qi * vel_t)
        # Update slab state to exact terminal displacement & velocity at end of interval.
        e_end = float(exp_gt[-1])
        c_end = float(cos_wt[-1])
        s_end = float(sin_wt[-1])
        state[m_i] = e_end * (x0 * c_end + ((v0 + g * x0) / w) * s_end)
        state[n + m_i] = float(exp_gt[-1] * vel_t[-1])


def _apply_patch_radiation(audio, patch_buffers, sr, total_len):
    """Convolve each engaged punch footprint with its retarded-time disk kernel."""
    for engaged_r, p_buf in patch_buffers.items():
        if not np.any(p_buf):
            continue
        kernel = _disk_delay_kernel(engaged_r, sr)
        patch = np.convolve(p_buf, kernel)
        audio += patch[:total_len]
