"""Small-signal motion of a modal receiver under an intermittently held flat punch."""
import math
import numpy as np
from scipy.linalg import expm
from .layer2_principled import C_AIR, RHO_AIR


def _state_step(stiffness, damping, drive, sr):
    """Exact zero-order-hold propagator, including forcing in N."""
    n, ports = drive.shape
    system = np.zeros((2 * n + ports, 2 * n + ports))
    system[:n, n:2 * n] = np.eye(n)
    system[n:2 * n, :n] = -stiffness
    system[n:2 * n, n:2 * n] = -damping
    system[n:2 * n, 2 * n:] = drive
    step = expm(system / sr)
    return step[:2 * n, :2 * n], step[:2 * n, 2 * n:]


def _tukey_antiderivative(u: np.ndarray, alpha: float) -> np.ndarray:
    """Exact antiderivative W(u) = int_0^u w(s) ds of unit-height symmetric Tukey window."""
    u = np.clip(np.asarray(u, dtype=float), 0.0, 1.0)
    if alpha <= 1.0e-12:
        return u.copy()
    r = 0.5 * min(1.0, float(alpha))
    out = np.empty_like(u)
    m1 = u < r
    m3 = u > (1.0 - r)
    m2 = (~m1) & (~m3)
    # Rise: w(s) = 0.5 * (1 - cos(pi*s/r)) -> int = 0.5 * (s - (r/pi) * sin(pi*s/r))
    if np.any(m1):
        s = u[m1]
        out[m1] = 0.5 * (s - (r / math.pi) * np.sin(math.pi * s / r))
    # Plateau: w(s) = 1 -> int = 0.5*r + (s - r) = s - 0.5*r
    if np.any(m2):
        out[m2] = u[m2] - 0.5 * r
    # Fall: w(s) = 0.5 * (1 - cos(pi*(1-s)/r)) -> int from (1-r) to s is
    #       0.5*(s - (1-r)) + 0.5*(r/pi)*sin(pi*(1-s)/r)
    if np.any(m3):
        s = u[m3]
        out[m3] = (1.0 - 1.5 * r) + 0.5 * (s - (1.0 - r) + (r / math.pi) * np.sin(math.pi * (1.0 - s) / r))
    return out


def _reconstruct_residual_pulse(extra_impulse: float, width_s: float, peak_force_n: float, sr: float) -> np.ndarray:
    """Reconstruct a smooth non-negative residual force pulse conserving impulse and honoring peak_force_n."""
    if extra_impulse <= 0.0 or width_s <= 0.0:
        return np.zeros(0, dtype=float)
    size = max(1, int(math.ceil(width_s * sr)))
    edges = np.minimum(np.arange(size + 1, dtype=float) / (width_s * sr), 1.0)
    # For a raised-cosine pulse (alpha=1), continuous peak is 2 * J / W.
    # For a Tukey pulse of taper fraction alpha in [0, 1], continuous peak is J / (W * (1 - alpha/2)).
    f_mean = extra_impulse / width_s
    if peak_force_n > 0.0 and peak_force_n < 2.0 * f_mean:
        alpha = float(np.clip(2.0 * (1.0 - f_mean / peak_force_n), 0.0, 1.0))
    else:
        alpha = 1.0
    w_int = _tukey_antiderivative(edges, alpha)
    w_tot = float(w_int[-1])
    if w_tot <= 0.0:
        return np.zeros(0, dtype=float)
    return sr * extra_impulse * np.diff(w_int) / w_tot


def _disk_delay_kernel(engaged_radius_m: float, sr: float) -> np.ndarray:
    """Analytical retarded-time semicircular projection kernel of a circular disk."""
    width = 2.0 * engaged_radius_m * math.sqrt(2.0 / 3.0) * sr / C_AIR
    if width <= 1.0e-9:
        return np.ones(1, dtype=float)
    u = np.clip(2.0 * np.arange(math.ceil(width) + 1) / width - 1.0, -1.0, 1.0)
    return np.diff(np.arcsin(u) + u * np.sqrt(1.0 - u * u)) / math.pi


def held_receiver(audio, plan, pulses, sr):
    if not math.isfinite(sr) or sr <= 0:
        raise ValueError("Sample rate must be finite and positive")
    bank = plan.body_b
    omega = 2.0 * np.pi * bank.frequency_hz
    n_modes = len(omega)
    total_len = len(audio)
    if n_modes == 0 or total_len == 0 or plan.punch_mass_kg <= 0.0:
        return
    gamma = np.log(1000.0) / bank.rt60_s
    inv_sqrt_m = 1.0 / np.sqrt(bank.mass_kg)
    stiffness = np.diag(np.r_[omega ** 2 + gamma ** 2, 0.0])
    damping = np.diag(np.r_[2.0 * gamma, 0.0])
    readout = bank.gain_rad * inv_sqrt_m
    quadrature = (
        np.zeros(n_modes, dtype=float)
        if bank.quadrature_gain is None
        else bank.quadrature_gain * inv_sqrt_m
    )
    n = n_modes + 1
    inv_sqrt_punch = 1.0 / math.sqrt(plan.punch_mass_kg)
    # The native 96-sample linear-phase decimator delays the force by
    # 48 output samples. Apply the same transport delay to captured loads.
    latency = 48

    # Build chronological event force windows and hold intervals across [0, total_len).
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
        res_begin = latency + round(contact.law.tau_c_s * sr)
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
            ev_idx = len(event_specs)
            event_specs.append({
                "g_start": g_start,
                "g_end": g_end,
                "force": ev_force,
                "native": ev_native,
                "port": port,
                "contact_port": contact_port,
                "has_fronts": bool(contact.panel_fronts),
                "k_hertz": contact.law.k_hertz,
                "diss_hc": contact.law.diss_hc,
                "engaged_radius_m": float(contact.engaged_radius_m),
            })
            raw_breaks.add(g_start)
            raw_breaks.add(g_end)
        else:
            ev_idx = len(event_specs)
            event_specs.append({
                "g_start": 0,
                "g_end": 0,
                "force": np.zeros(0, dtype=float),
                "native": np.zeros(0, dtype=float),
                "port": port,
                "contact_port": contact_port,
                "has_fronts": bool(contact.panel_fronts),
                "k_hertz": contact.law.k_hertz,
                "diss_hc": contact.law.diss_hc,
                "engaged_radius_m": float(contact.engaged_radius_m),
            })

        for t_h, d_h, p_h, comp_h in contact.load_intervals:
            h_a = max(0, min(total_len, start + latency + round(float(t_h) * sr)))
            h_b = max(0, min(total_len, start + latency + round(float(t_h + d_h) * sr)))
            if h_b > h_a and p_h > 0.0:
                hold_spans.append((h_a, h_b, float(contact.time_s), float(p_h), float(comp_h), ev_idx))
                raw_breaks.add(h_a)
                raw_breaks.add(h_b)

    if not event_specs:
        return

    # Sort holds deterministically in chronological order (invariant to input event list order).
    hold_spans.sort(key=lambda h: (h[0], h[1], h[2], h[3], h[4]))
    breaks = sorted(b for b in raw_breaks if 0 <= b <= total_len)

    # Single chronological slab state across ALL events and holds.
    state = np.zeros(2 * n, dtype=float)
    was_loaded = False
    active_hold_ev: int | None = None
    origin = np.zeros(2 * n, dtype=float)
    # Accumulate covered-patch pressure per engaged_radius_m for causal disk-delay radiation.
    patch_buffers: dict[float, np.ndarray] = {}

    for left, right in zip(breaks, breaks[1:]):
        if right <= left:
            continue
        # Find active forcing events on [left, right).
        forcing_evs = [idx for idx, sp in enumerate(event_specs) if sp["g_start"] <= left < sp["g_end"]]
        # Find active hold (chronologically latest-starting overlapping hold, independent of input order).
        hold_match = None
        for h_a, h_b, _ct, p_h, comp_h, ev_idx in hold_spans:
            if h_a <= left < h_b:
                hold_match = (p_h, comp_h, ev_idx)
        normal = hold_match[0] if hold_match is not None else 0.0
        compliance = hold_match[1] if hold_match is not None else 0.0
        hold_ev_idx = hold_match[2] if hold_match is not None else None

        # Fast exact analytical path for unforced, unloaded free-vibration intervals.
        if not forcing_evs and normal <= 0.0:
            was_loaded = False
            active_hold_ev = None
            origin[n - 1] = 0.0
            state[n - 1] = 0.0
            state[2 * n - 1] = 0.0
            q_b = state[:n_modes]
            v_b = state[n:2 * n - 1]
            if not (np.any(q_b) or np.any(v_b)):
                continue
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
            continue

        # Build coupled stiffness/damping matrices and multi-event drive columns.
        k = stiffness.copy()
        c = damping.copy()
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
        else:
            port_hold = None
            relative_hold = None

        # Columns: for each active forcing event, board drive + tip drive.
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
                p_buf = np.zeros(total_len, dtype=float)
                patch_buffers[engaged_r] = p_buf

        state -= origin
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
            audio[j] += (readout / omega) @ modal_accel - quadrature @ state[n:2 * n - 1]
            if p_buf is not None:
                tip_accel = (float(state[2 * n - 1]) - tip_velocity) * sr * inv_sqrt_punch
                p_buf[j] = RHO_AIR * (engaged_r ** 2) / 2.0 * (tip_accel - float(port_hold @ phys_accel))
        state += origin

    # Causal retarded-time disk convolution for each engaged punch footprint.
    for engaged_r, p_buf in patch_buffers.items():
        if not np.any(p_buf):
            continue
        kernel = _disk_delay_kernel(engaged_r, sr)
        patch = np.convolve(p_buf, kernel)
        audio += patch[:total_len]
