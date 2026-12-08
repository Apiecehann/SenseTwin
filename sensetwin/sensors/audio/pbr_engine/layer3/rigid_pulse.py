"""Modal impulse pulses and the native principled kernel call."""
from __future__ import annotations
from .common import *  # noqa: F401,F403
from .common import _CAPTIVE_RELAXATION_S  # noqa: F401


class RigidPulseMixin:
    @staticmethod
    def _render_modal_impacts(bank, events, n_samples, moving_mass, material, receiver, *, include_direct: bool = True):
        """Finite-duration contact impulses excite a bank with energy-bounded SI velocity pickups."""
        out = np.zeros(n_samples)
        if n_samples <= 0:
            return out
        impedance = math.sqrt(receiver.density_kg_m3*receiver.contact_modulus_pa)
        air = PrincipledLayer2.AIR_IMPEDANCE
        transmission = 4*air*impedance/(air+impedance)**2
        radius = (3*moving_mass/(4*math.pi*material.density_kg_m3))**(1/3)
        stiffness = PrincipledLayer2.reduced_modulus(material, receiver)
        clip_end = n_samples / float(SR)
        pickups_2d = np.asarray(bank.per_event_pickup_gains, dtype=np.float64)
        n_rows = pickups_2d.shape[0] if pickups_2d.ndim == 2 else 0
        for ev_idx, event in enumerate(events):
            if not (0.0 <= event.time_s < clip_end) or event.energy_j <= 0.0:
                continue
            at = int(round(event.time_s * SR))
            if at < 0 or at >= n_samples:
                continue
            speed = abs(event.v_impact_m_s or math.sqrt(2*event.energy_j/moving_mass))
            tau = event.tau_c_s or PrincipledLayer2.hertz_duration(moving_mass,radius,stiffness,speed)
            width = max(2, math.ceil(tau*SR))
            pulse = np.sin(math.pi*(np.arange(width)+.5)/width)
            impulse = math.sqrt(2*moving_mass*event.energy_j)
            # Compact compression wave from the change in contact force.
            if include_direct:
                edge = np.diff(pulse, prepend=0., append=0.)
                size = min(len(edge), n_samples-at)
                out[at:at+size] += (edge[:size]/np.linalg.norm(edge)
                                    *math.sqrt(SR*event.energy_j*air*transmission/(4*math.pi)))
            if len(bank.frequency_hz) == 0 or n_rows == 0:
                continue
            # Use per-event pickup row when provided, otherwise broadcast row 0 deliberately.
            row_p = pickups_2d[ev_idx] if ev_idx < n_rows else pickups_2d[0]
            # Bound total deposited modal kinetic energy (1/2)*J^2*sum(p_j^2/M_j) <= E_in.
            y_tot = float(np.sum((row_p ** 2) / bank.mass_kg))
            eff_impulse = min(impulse, math.sqrt(2.0 * event.energy_j / y_tot)) if y_tot > 0.0 else 0.0
            if eff_impulse <= 0.0:
                continue
            pulse_norm = pulse / pulse.sum()
            for hz, rt, mass, readout, pickup in zip(bank.frequency_hz, bank.rt60_s, bank.mass_kg,
                                                      bank.gain_rad, row_p):
                if pickup == 0.0 or readout == 0.0:
                    continue
                size = min(n_samples-at, math.ceil(rt*SR)+width)
                t = np.arange(size)/SR
                gamma = math.log(1000.0) / rt
                w = 2.0 * math.pi * hz
                # Exact damped-velocity Green function (zero displacement integral).
                response = np.exp(-gamma * t) * (np.cos(w * t) - (gamma / w) * np.sin(w * t))
                out[at:at+size] += (eff_impulse * readout * pickup / mass
                                    * np.convolve(response, pulse_norm)[:size])
        return GLOBAL_MIC_GAIN*out

    @staticmethod
    def _contact_pulse_stride(contact) -> int:
        # Hunt-Crossley damped rebound duration scales with b = diss_hc * v as ~tau * b^0.65.
        b_hc = max(0.0, float(contact.law.diss_hc) * float(contact.velocity_m_s))
        factor = max(8.0, 2.5 + 1.2 * (b_hc ** 0.65))
        return math.ceil(SR * float(contact.law.tau_c_s) * factor) + 128

    @staticmethod
    def _render_quadrature_bank_py(bank, plan_contacts, pulses, seating, n: int) -> np.ndarray:
        """Exact complex Rayleigh radiation bank matching loaded_contact.py & sdt_pbr_render_principled_impacts_quad."""
        out = np.zeros(n, dtype=np.float64)
        nm = len(bank.frequency_hz)
        if nm == 0 or not len(plan_contacts):
            return out
        quad = bank.quadrature_gain if bank.quadrature_gain is not None else np.zeros(nm, dtype=np.float64)
        pickups = np.asarray(bank.per_event_pickup_gains, dtype=np.float64)
        seating_arr = np.asarray(seating, dtype=np.float64) if seating is not None else None
        ln1000 = math.log(1000.0)
        for j in range(nm):
            hz = float(bank.frequency_hz[j])
            rt = float(bank.rt60_s[j])
            mass = float(bank.mass_kg[j])
            gain = float(bank.gain_rad[j])
            q_gain = float(quad[j])
            drive = np.zeros(n, dtype=np.float64)
            for e_i, c in enumerate(plan_contacts):
                st = math.floor(c.time_s * SR)
                if st >= n:
                    continue
                nf = pulses[e_i]
                nz = np.flatnonzero(nf != 0.0)
                if not len(nz):
                    continue
                ln = min(int(nz[-1]) + 1, n - st)
                if ln > 0:
                    drive[st : st + ln] += (float(pickups[e_i, j]) / (mass * SR)) * nf[:ln]
            angle = 2.0 * math.pi * hz / SR
            gamma = ln1000 / rt
            rad = math.exp(-gamma / SR)
            c_rot = rad * math.cos(angle)
            s_rot = rad * math.sin(angle)
            q_r = gamma / (2.0 * math.pi * hz)
            re_v = 0.0
            im_v = 0.0
            for i in range(n):
                dec = float(seating_arr[i]) if seating_arr is not None else 1.0
                nxt = (c_rot * re_v - s_rot * im_v) * dec + float(drive[i])
                im_v = (s_rot * re_v + c_rot * im_v) * dec
                re_v = nxt
                out[i] += gain * (-2.0 * q_r * re_v - (1.0 - q_r * q_r) * im_v) - q_gain * (re_v - q_r * im_v)
        return out

    def _principled_native(self, plan: CompiledImpactPlan, n, seating):
        if not hasattr(self.sdt_so, "sdt_pbr_render_principled_impacts"):
            raise RuntimeError("Rigid contact requires the v6 native principled impact symbol")
        def modes(bank):
            return np.column_stack((bank.frequency_hz, bank.rt60_s, bank.mass_kg, bank.gain_rad))
        a, b = plan.body_a, plan.body_b
        rows = np.array([(c.time_s, c.velocity_m_s, c.mass_eff_kg, c.law.k_hertz,
                          c.law.diss_hc, c.law.tau_c_s) for c in plan.contacts], dtype=np.float64)
        # Room for heavily damped Hunt-Crossley release and the causal decimation filter tail.
        stride = max(self._contact_pulse_stride(c) for c in plan.contacts)
        pulses = np.zeros((len(rows), stride))
        derivatives = np.zeros_like(pulses)
        audio, force, df = (np.zeros(n) for _ in range(3))
        # Causal rail-punch receiver dispatch: always advance body_b via single chronological
        # slab solver whenever punch_mass_kg > 0 so appending a late hold never alters earlier strikes!
        held = plan.punch_mass_kg > 0.0
        modes_a = np.ascontiguousarray(modes(a), dtype=np.float64)
        native_b = np.ascontiguousarray(modes(b)[:0] if held else modes(b), dtype=np.float64)
        pickup_a = np.ascontiguousarray(a.per_event_pickup_gains, dtype=np.float64)
        native_pickup_b = np.ascontiguousarray(b.per_event_pickup_gains[:, :len(native_b)], dtype=np.float64)
        seating_arr = np.ascontiguousarray(seating, dtype=np.float64)
        if seating_arr.ndim != 1 or len(seating_arr) != n:
            raise ValueError(f"seating_decay length mismatch: got {seating_arr.shape}, expected ({n},)")
        if len(modes_a) > 0 and pickup_a.shape != (len(rows), len(modes_a)):
            raise ValueError(f"ev_pickup_a shape mismatch: got {pickup_a.shape}, expected ({len(rows)}, {len(modes_a)})")
        if len(native_b) > 0 and native_pickup_b.shape != (len(rows), len(native_b)):
            raise ValueError(f"ev_pickup_b shape mismatch: got {native_pickup_b.shape}, expected ({len(rows)}, {len(native_b)})")
        has_quad_a = a.quadrature_gain is not None and len(modes_a) > 0
        has_quad_b = (not held) and b.quadrature_gain is not None and len(native_b) > 0
        if has_quad_a and np.asarray(a.quadrature_gain).shape != (len(modes_a),):
            raise ValueError(f"quad_a length mismatch: {np.asarray(a.quadrature_gain).shape} vs {len(modes_a)}")
        if has_quad_b and np.asarray(b.quadrature_gain).shape != (len(native_b),):
            raise ValueError(f"quad_b length mismatch: {np.asarray(b.quadrature_gain).shape} vs {len(native_b)}")
        has_quad_sym = hasattr(self.sdt_so, "sdt_pbr_render_principled_impacts_quad")
        if has_quad_sym and (has_quad_a or has_quad_b):
            qa_arr = np.ascontiguousarray(a.quadrature_gain, dtype=np.float64) if has_quad_a else None
            qb_arr = np.ascontiguousarray(b.quadrature_gain, dtype=np.float64) if has_quad_b else None
            p_qa = qa_arr.ctypes.data_as(C.POINTER(C.c_double)) if qa_arr is not None else C.POINTER(C.c_double)()
            p_qb = qb_arr.ctypes.data_as(C.POINTER(C.c_double)) if qb_arr is not None else C.POINTER(C.c_double)()
            rc = self.sdt_so.sdt_pbr_render_principled_impacts_quad(
                modes_a, len(modes_a), p_qa, pickup_a,
                native_b, len(native_b), p_qb, native_pickup_b,
                rows, len(rows), seating_arr, SR, audio, force, df, pulses, derivatives, stride, n)
        else:
            # Fallback for older DLL/SO without _quad symbol: exclude quad banks from legacy call
            # and render them in Python with exact complex Rayleigh quadrature!
            call_a = modes_a[:0] if has_quad_a else modes_a
            call_pa = pickup_a[:, :len(call_a)]
            call_b = native_b[:0] if has_quad_b else native_b
            call_pb = native_pickup_b[:, :len(call_b)]
            rc = self.sdt_so.sdt_pbr_render_principled_impacts(
                call_a, len(call_a), np.ascontiguousarray(call_pa, dtype=np.float64),
                call_b, len(call_b), np.ascontiguousarray(call_pb, dtype=np.float64),
                rows, len(rows), seating_arr, SR, audio, force, df, pulses, derivatives, stride, n)
            if not rc:
                if has_quad_a:
                    audio += self._render_quadrature_bank_py(a, plan.contacts, pulses, seating_arr, n)
                if has_quad_b:
                    audio += self._render_quadrature_bank_py(b, plan.contacts, pulses, seating_arr, n)
        if rc:
            raise RuntimeError(f"Principled native impact solver returned {rc}")
        if held:
            from ..loaded_contact import held_receiver
            held_receiver(audio, plan, pulses, SR)
        return audio, force, df, pulses, derivatives
