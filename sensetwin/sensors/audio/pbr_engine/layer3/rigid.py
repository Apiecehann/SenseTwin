"""Rigid mechanisms for the acoustic renderer."""
from __future__ import annotations

from .common import *  # noqa: F401,F403
from .common import _CAPTIVE_RELAXATION_S  # noqa: F401


class RigidMixin:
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

    @staticmethod
    def _driven_load(audio, start, bank, event_index, contact, force):
        """Modal velocity from actuator impulse continuing after the elastic collision."""
        from scipy.signal import fftconvolve
        impulse, duration, peak_force = contact.measured_load
        residual = float(impulse) - float(np.sum(force)) / SR
        remaining = float(duration) - float(contact.law.tau_c_s)
        if residual <= 0.0 or remaining <= 1.0 / SR or not len(bank.frequency_hz):
            return
        # Align with the native 96-sample linear-phase decimator's 48-sample transport delay.
        start += 48 + round(contact.law.tau_c_s * SR)
        if start >= len(audio):
            return
        # Peak-bounded smooth residual force conserving impulse and honoring peak_force ceiling.
        res_force = _reconstruct_residual_pulse(residual, remaining, float(peak_force), SR)
        size = min(len(audio) - start, len(res_force))
        if size <= 0:
            return
        impulses = res_force[:size] / SR
        tail = min(len(audio)-start, math.ceil(SR*max(bank.rt60_s)))
        t = np.arange(tail)/SR
        # Same damped-velocity / complex Rayleigh Green function and signed pickup as the native solver.
        decay = np.log(1000.)/bank.rt60_s
        omega = 2*np.pi*bank.frequency_hz
        readout = bank.per_event_pickup_gains[event_index]*bank.gain_rad/bank.mass_kg
        has_quad = bank.quadrature_gain is not None
        quad_read = (bank.per_event_pickup_gains[event_index]*bank.quadrature_gain/bank.mass_kg) if has_quad else np.zeros_like(readout)
        response = np.zeros(tail)
        for rate, w, gain, qg in zip(decay, omega, readout, quad_read):
            env = np.exp(-rate * t)
            c_wt = np.cos(w * t)
            s_wt = np.sin(w * t)
            q_r = rate / w
            if has_quad:
                response += env * (gain * (-2.0 * q_r * c_wt - (1.0 - q_r * q_r) * s_wt) - qg * (c_wt - q_r * s_wt))
            else:
                response += gain * env * (c_wt - q_r * s_wt)
        contribution = fftconvolve(impulses,response)
        count = min(len(audio)-start,len(contribution))
        audio[start:start+count] += contribution[:count]

    def _radiate_contacts(self, audio, plan, pulses, derivatives, pair_seed):
        # Retarded acceleration of an equivalent volume source. A sphere's
        # slice-area density integrates to 3u^2-2u^3 over transit fraction u.
        # Integrate each sample bin exactly to preserve impulse at any size.
        width = plan.acoustic_transit_s*SR
        u = np.minimum(np.arange(math.ceil(width)+1)/width, 1.)
        aperture = np.diff(u*u*(3-2*u))
        for index,(c, force, df) in enumerate(zip(plan.contacts, pulses, derivatives)):
            start = math.floor(c.time_s*SR)
            if c.measured_load and plan.punch_mass_kg <= 0.0:
                self._driven_load(audio,start,plan.body_b,index,c,force)
            stride = self._contact_pulse_stride(c)
            force, df = force[:stride], df[:stride]
            # Include the causal low-pass ring-down even for an isolated short pulse.
            count = min(len(audio)-start, len(force)+len(aperture)-1+math.ceil(8*SR/c.cutoff_hz))
            size = min(count, len(force))
            direct = np.convolve(df[:size], aperture)[:count]
            # The native derivative already has the Hertz pulse spectrum
            # and anti-alias filter. Retardation across the body is the
            # remaining spatial filter on rigid-body acceleration sound.
            if plan.resolved_contact:
                audio[start:start+len(direct)] += direct*c.direct_pa_per_n_s
            else:
                # Compatibility transfer for old observations with inferred geometry.
                excitation = np.zeros(count)
                excitation[:len(direct)] = direct*c.direct_pa_per_n_s
                rng = np.random.default_rng(pair_seed + start)
                excitation[:size] += force[:size]*rng.standard_normal(size)*c.texture_pa_per_n
                audio[start:start+count] += sosfilt(butter(4, c.cutoff_hz, fs=SR, output="sos"), excitation)
            if c.skin_pa_per_n:
                # The contact-radius breathing motion follows the compressive
                # force envelope over the loading half-cycle.
                skin = np.zeros(count)
                skin[:size] = force[:size]*c.skin_pa_per_n
                skin_lp = butter(2, min(.45*SR, .5/c.law.tau_c_s), fs=SR, output="sos")
                audio[start:start+count] += sosfilt(skin_lp, skin)
            for pressure,low,high in c.panel_fronts:
                high = min(high,.45*SR)
                if low < high:
                    length = min(len(audio)-start, len(force)+math.ceil(8*SR/(2*math.pi*low)))
                    drive = np.zeros(length)
                    drive[:min(length,len(force))] = force[:length]
                    band = butter(1,[low,high],btype="bandpass",fs=SR,output="sos")
                    audio[start:start+length] += pressure*sosfilt(band,drive)
            for port_index, port in enumerate(c.volume_radiators):
                # H(s) = s^2/(s^2+2*gamma*s+omega0^2). A full compression-
                # release cycle displaces zero net air; the force itself has DC.
                gamma = math.log(1000)/port.rt60_s
                omega0_sq = (2*math.pi*port.frequency_hz)**2+gamma**2
                k = 2*SR
                den = [k*k+2*gamma*k+omega0_sq, 2*(omega0_sq-k*k), k*k-2*gamma*k+omega0_sq]
                num = np.array([1., -2., 1.])*k*k*port.pressure_per_n
                length = min(len(audio)-start, len(force)+math.ceil(2*port.rt60_s*SR))
                padded_force = np.zeros(length)
                padded_force[:min(length, len(force))] = force[:length]
                pressure = lfilter(num, den, padded_force)
                # Add the missing coherence time in quadrature with the
                # contact pulse width. Long pulses already resolve the face.
                spread_sq = 1/port.coherent_bandwidth_hz**2 - 1/c.cutoff_hz**2
                if spread_sq > (2/SR)**2:
                    aperture_lp = butter(2, 1/math.sqrt(spread_sq), fs=SR, output="sos")
                    pressure = sosfilt(aperture_lp, pressure)
                if port.vent_time_s:
                    release = -math.expm1(-1/(SR*port.vent_time_s))
                    pressure = lfilter([release], [1., release-1.], pressure)
                    if port.puff_pa_per_n:
                        scattered = self._porous_breath(
                            pressure,
                            port.breath_band_hz,
                            (pair_seed, start, port_index),
                        )
                        pressure += scattered*(port.puff_pa_per_n/port.pressure_per_n)
                audio[start:start+length] += pressure
        if plan.enclosure_work_j:
            self._bound_enclosure_pressure(audio, plan)

    def _bound_enclosure_pressure(self, audio, plan):
        # Pressure is in Pa at one metre. The hemispherical sum includes the
        # direct pulse, bending front and all ringing modes of both bodies.
        # Credit work at each strike, so overlapping tails cannot spend a
        # future strike's energy. Only an overdriven port needs sample updates.
        strikes = sorted((math.floor(c.time_s*SR), work, c.cutoff_hz)
                         for c, work in zip(plan.contacts, plan.enclosure_work_j))
        balance = 0.  # Sum of squared one-metre pressure samples available.
        for i, (start, work, cutoff) in enumerate(strikes):
            balance += work * (SR * PrincipledLayer2.AIR_IMPEDANCE / (2*math.pi))
            end = strikes[i+1][0] if i+1 < len(strikes) else len(audio)
            segment = audio[start:end]
            if not len(segment):
                continue
            # Release at most one contact-bandwidth energy decay per sample.
            fraction = -math.expm1(-4*math.pi*cutoff/SR)
            demand = np.sum(segment**2)
            if demand <= fraction*balance:
                balance -= demand
                continue
            for j, pressure in enumerate(segment):
                available = max(0., balance*fraction)
                if pressure**2 > available:
                    segment[j] = math.copysign(math.sqrt(available), pressure)
                balance -= segment[j]**2

    def _render_principled_rigid_contact(self, obs: CausalSceneObservation):
        if any(e.v_impact_m_s is None for e in obs.events):
            obs = replace(obs,events=[replace(e) for e in obs.events])
            resolve_strike_kinematics(obs)
        a, b, table = self._contact_geometry(obs)
        source, _ = contact_pair_names(obs.scene_bodies)
        if a.is_static and obs.scene_bodies.get(source,{}).get("kinematic"):
            # The actuator prescribes rigid motion. Its elastic modes still have inertia.
            a = replace(a,is_static=False)
        guided = obs.mechanism_kind == "planar_guided_slide"
        # Bind guided slide receiver to b (not an unrelated backing table).
        surface = (b if guided or b.shape == "thin_bowl_shell" or a.support_boundary == "nested_in_vessel" or obs.is_rolling_cascade else table) or b
        if (obs.separate_slide_surface or
                (obs.primary_shape and a.shape == b.shape == "solid_block" and table is None and obs.slide_surface_material)
                or (obs.primary_shape and obs.slide_surface_material
                                         and obs.slide_surface_material != surface.material and not obs.is_rolling_cascade)):
            surface_mat = resolve_si_material(obs.slide_surface_material)
            dims = obs.slide_dims_m or obs.table_dims_m or (obs.support_length_m, .65*obs.support_length_m, .035*obs.support_length_m)
            thick_platform = obs.separate_slide_surface and a.shape == "solid_block" and dims[2] >= min(dims[:2])/4
            surface = BodyGeometrySpec(surface_mat.name, "solid_block" if thick_platform else "flat_table",
                                       surface_mat.density_kg_m3*math.prod(dims), dims, material_prior=surface_mat)
        if obs.scene_bodies and (obs.separate_slide_surface or obs.mechanism_kind in {"curved_track_roll","solid_sphere_roll_collide"}):
            support = obs.scene_bodies.get("support",{})
            dims = support.get("dims_m")
            floor = support.get("floor_dims_m")
            mesh_panel = (surface.shape == "flat_plate" and support.get("kinematic") and
                          "Mesh" in support.get("primitives", ()) and support.get("mass_kg"))
            if dims and surface.shape != "thin_bowl_shell" and obs.primary_geometry_basis!="physical_spec" and (floor or mesh_panel or dims[2] > 0.25 * min(dims[:2])):
                # A formed mesh panel's enclosing box includes air. Its measured
                # areal mass gives the equivalent flat gauge when no floor is tagged.
                mat = surface.material_prior if surface.material_prior is not None else resolve_si_material(surface.material)
                mass = support.get("mass_kg") or mat.density_kg_m3*math.prod(dims)
                gauge = min(dims[2], mass / (mat.density_kg_m3 * dims[0] * dims[1]))
                plate = floor or (dims[0], dims[1], gauge)
                surface = BodyGeometrySpec(mat.name, "flat_table", mass, plate, plate[2], "table_resting", material_prior=mat)
        mat_a = a.material_prior if a.material_prior is not None else resolve_si_material(a.material)
        mat_b = b.material_prior if b.material_prior is not None else resolve_si_material(b.material)
        events = []
        rail_events = []
        landing_events = []
        rail = obs.scene_bodies.get("guide_left", {}) or obs.scene_bodies.get("guide_right", {})
        for ev in obs.events:
            if 0 <= ev.time_s < min(obs.duration_s, obs.n_samples/SR) and ev.energy_j > 0:
                # Older observations expose radius without azimuth.
                dx = ev.rel_dx_m if ev.rel_dx_m or ev.rel_dy_m else ev.rel_r_xy_m
                dy = ev.rel_dy_m
                if a.support_boundary == "nested_in_vessel":
                    # Tracked centre offsets locate the cup lip on the bowl.
                    offset = math.hypot(dx, dy)
                    radius = min(b.radius_m, offset+a.radius_m)
                    dx, dy = (dx*radius/offset, dy*radius/offset) if offset else (radius, 0.)
                i = math.ceil(ev.time_s*SR)-1
                on_support = i >= 0 and (
                    (len(obs.load_n_48k) == obs.n_samples and obs.load_n_48k[i] > 0)
                    or (len(obs.power_w_48k) == obs.n_samples and obs.power_w_48k[i] > 0))
                dest = rail_events if ev.event_role=="rail_clank" and rail.get("dims_m") else events
                if ev.event_role == "landing" and obs.mechanism_kind == "curved_track_roll" and table is not None:
                    dest = landing_events
                dest.append(ImpactEvent(ev.time_s, ev.v_impact_m_s or 0., (dx, dy, ev.rel_dz_m),
                                          ev.energy_j, a_on_support=on_support and (table is not None) and (b != table),
                                          contact_kd=ev.contact_kd, measured_load=ev.measured_load, load_intervals=ev.load_intervals))
        bases = (obs.primary_geometry_basis, obs.secondary_geometry_basis)
        authored = {"physical_spec","config","usda","usd","archived_usda","collider_floor"}
        resolved = bool(obs.primary_shape and obs.secondary_shape and
                        (obs.scene_bodies or all(basis in authored for basis in bases) or
                         ("physical_spec" in bases and obs.reduced_contact_radius_m is not None)))
        plan = PrincipledLayer2.compile_two_body_impact_plan(mat_a, mat_b, a, b, events,
                                                            table, obs.contact_kd, pair_contact_radius_m=obs.reduced_contact_radius_m,
                                                            pair_damping_scale=obs.source_damping_scale,
                                                            resolved_geometry=resolved)
        n = obs.n_samples
        audio = np.zeros(n)
        seed = zlib.crc32(repr((a, surface)).encode())
        if obs.joint_submode == "tape_measure" and plan.contacts:
            plan = replace(plan, body_a=self._captive_bank(plan.body_a),
                           body_b=self._captive_bank(plan.body_b))
        if obs.slide_submode == "ridged_scrape" and plan.contacts:
            # Sliding maintains a dissipative constraint across each tooth.
            # Plate point impedance loads both free banks during this contact.
            h = b.wall_thickness_m or min(b.dims_m)
            load = 8*h*h*math.sqrt(mat_b.density_kg_m3*mat_b.youngs_pa/(12*(1-mat_b.poisson**2)))
            def loaded(bank):
                rt_new = math.log(1000)/(math.log(1000)/bank.rt60_s + load/(2*bank.mass_kg))
                eta_new = np.log(1000.0)/(math.pi*bank.frequency_hz*rt_new) if len(bank.frequency_hz) else bank.loss_eta
                return replace(bank, rt60_s=rt_new, loss_eta=eta_new)
            plan = replace(plan, body_a=loaded(plan.body_a), body_b=loaded(plan.body_b))
        if plan.contacts:
            decay = self._seating_decay(obs, plan.contacts, a, b)
            audio, _, _, pulses, derivatives = self._principled_native(plan, n, decay)
            self._radiate_contacts(audio, plan, pulses, derivatives, seed)
        if landing_events:
            tabletop = table.material_prior or resolve_si_material(table.material)
            landing_plan = PrincipledLayer2.compile_two_body_impact_plan(mat_a, tabletop, a, table, landing_events)
            landing_audio, _, _, pulses, derivatives = self._principled_native(landing_plan, n, np.ones(n))
            self._radiate_contacts(landing_audio, landing_plan, pulses, derivatives, seed)
            audio += landing_audio
        rolling = obs.mechanism_kind in {"solid_sphere_roll_collide", "curved_track_roll", "heavy_disc_precession"} or obs.is_rolling_cascade
        # Resolve moving body and friction coefficient BEFORE converting work/speed.
        moving = b if obs.slide_body_is_secondary else a
        slide_mu = obs.contact_mu if obs.slide_mu_override is None else obs.slide_mu_override
        split = n
        if obs.separate_slide_surface and not rolling:
            # Only a landing transfers the slider. A lateral collision with
            # another body leaves the original supporting surface in use.
            landing = min((e.time_s for e in obs.events if e.energy_j > 0 and
                           ("landing" in e.event_role or
                            (e.event_role == "primary" and b.shape in {"flat_plate", "porous_mat"}))),
                          default=obs.duration_s)
            split = min(n, max(0, math.ceil(landing*SR)))
        friction_mu = slide_mu if split == n else np.where(np.arange(n) < split, slide_mu, obs.contact_mu)
        raw_speed = obs.travel_speed_48k if rolling else obs.slip_speed_48k
        signed_speed = np.asarray(raw_speed, dtype=np.float64) if len(raw_speed) == n else None
        speed = np.abs(raw_speed)
        slip_48k = np.abs(obs.slip_speed_48k) if len(obs.slip_speed_48k) == n else np.zeros(n)
        power = np.maximum(obs.power_w_48k, 0.)
        measured_power = len(power) == n
        has_load = len(obs.load_n_48k) == n
        load_48k = np.maximum(obs.load_n_48k, 0.) if has_load else np.zeros(n)
        smooth_patch = self._smooth_contact_patch(obs)
        preload = obs.initial_contact_load_n
        edge_contact = bool(
            obs.scene_bodies and obs.primary_geometry_basis != "physical_spec"
            and (obs.slide_submode in {"spatula", "ridged_scrape"} or obs.mechanism_kind == "curved_track_roll")
        )
        slide_kd = (
            obs.contact_kd
            if (obs.contact_kd and (smooth_patch or obs.scene_bodies and obs.primary_geometry_basis != "physical_spec"))
            else None
        )
        roll_rad = (obs.primary_radius_m or obs.rolling_radius_m or moving.radius_m) if rolling else None
        roll_fric = (obs.rolling_friction_m if (obs.rolling_friction_m is not None and not obs.is_rolling_cascade) else None)
        slide = None
        is_seam_cross = bool(guided and obs.slide_submode == "seam_cross")
        seam_before = None
        seam_mu0 = obs.seam_panel_mu[0] if len(obs.seam_panel_mu) >= 1 else slide_mu
        seam_mu1 = obs.seam_panel_mu[1] if len(obs.seam_panel_mu) >= 2 else slide_mu
        mov_mat = moving.material_prior if (moving.material_prior is not None and moving.material_prior.name == moving.material) else resolve_si_material(moving.material)
        surf_mat = surface.material_prior if (surface.material_prior is not None and surface.material_prior.name == surface.material) else resolve_si_material(surface.material)
        # A prescribed support has infinite fixture inertia at the contact
        # port. Its local elastic modes can still radiate on a shaped ramp.
        fixture_mass = math.inf if obs.scene_bodies.get("support", {}).get("kinematic") else 0.
        def slider_stock():
            stock = material_name(obs.source_body_material) if smooth_patch and obs.source_body_material else None
            return resolve_si_material(stock) if stock else mov_mat

        if is_seam_cross:
            if len(obs.seam_fraction_48k) == n:
                seam_before = 1.-obs.seam_fraction_48k
            elif len(obs.seam_state_48k) == n:
                seam_before = obs.seam_state_48k == 0
            else:
                crossing = min((e.time_s for e in obs.events if e.event_role == "seam_tick"), default=obs.duration_s)
                seam_before = np.arange(n) < math.ceil(crossing * SR)
        rail_work = np.zeros(0)
        rail_loaded = guided and rail.get("dims_m") and len(obs.rail_load_n_48k)==n and len(speed)==n
        if rail_loaded:
            rail_name = "guide_left" if obs.scene_bodies.get("guide_left") else "guide_right"
            source_name, _ = contact_pair_names(obs.scene_bodies)
            params = contact_parameters(obs.contact_materials, (source_name, rail_name), obs.scene_bodies)
            rail_mu = params.get("contact_mu", slide_mu)
            rail_work = np.maximum(0., obs.rail_load_n_48k)*speed*rail_mu
        if guided and has_load and len(speed) == n:
            mu_t = (seam_before*seam_mu0 + (1.-seam_before)*seam_mu1
                    if seam_before is not None else slide_mu)
            floor_work = mu_t*load_48k*speed
            if measured_power:
                demand = floor_work + rail_work if rail_loaded else floor_work
                fraction = np.minimum(1., np.divide(power, demand, out=np.zeros(n), where=demand>0))
                if rail_loaded:
                    rail_work *= fraction
                floor_work *= fraction
            power = floor_work
        elif rolling and not measured_power and has_load and (len(speed) == n or len(obs.slip_speed_48k) == n):
            # Compute both normal rolling work and tangential slip work BEFORE testing positive power,
            # so pure slip at zero center travel is never silently dropped!
            slide = PrincipledLayer2.compile_two_body_slide_plan(
                mov_mat, surf_mat,
                moving, surface, slide_mu, support_table=table, rolling=True, guided=False, fixture_mass_kg=fixture_mass,
                contact_kd=slide_kd, smooth_patch=smooth_patch, edge_contact=edge_contact, preload_n=preload,
                slider_material=slider_stock(),
                rolling_friction_m=roll_fric, roll_radius_m=roll_rad,
            )
            trav = speed if len(speed) == n else np.zeros(n)
            normal_work_roll = trav * slide.roll_slope
            power = load_48k * (normal_work_roll + slide.mu * slip_48k)
            speed = np.where(trav > 0.0, trav, slip_48k)
        elif rolling and measured_power and len(obs.slip_speed_48k) == n:
            # Even with a measured power meter, pure-slip rolling at zero center travel drives asperities via slip!
            trav = speed if len(speed) == n else np.zeros(n)
            speed = np.where(trav > 0.0, trav, slip_48k)
        elif not measured_power and has_load and len(speed) == n:
            power = np.maximum(0., friction_mu * load_48k * speed)

        if len(power) == n and np.any(power > 0):
            if len(speed) != n:
                denom_load = np.where(load_48k > 0., load_48k, moving.mass_kg*9.81)
                speed = power / np.maximum(friction_mu * denom_load, 1.e-12)
            if slide is None:
                slide = PrincipledLayer2.compile_two_body_slide_plan(
                    mov_mat, surf_mat,
                    moving, surface, slide_mu, support_table=table, rolling=rolling, guided=guided, fixture_mass_kg=fixture_mass,
                    contact_kd=slide_kd, smooth_patch=smooth_patch, edge_contact=edge_contact, preload_n=preload,
                    slider_material=slider_stock(),
                    rolling_friction_m=roll_fric, roll_radius_m=roll_rad,
                )
            normal_share = None
            if rolling:
                load_eff = load_48k if has_load else np.full(n, moving.mass_kg * 9.81)
                trav_eff = np.abs(obs.travel_speed_48k) if len(obs.travel_speed_48k) == n else speed
                if measured_power:
                    traction_work = slide.rolling_work_fraction * slide.mu * load_eff * speed
                    normal_share = np.clip(1.0 - power / np.maximum(traction_work, 1.e-12), 0.0, 1.0)
                    # Build rolling arc over one radius; reset cleanly at any observed stop or contact loss!
                    travel_arc = np.cumsum(trav_eff / SR)
                    stopped = (trav_eff <= 1.0e-6) | (load_eff <= 0.0) | (power <= 0.0)
                    origin = np.maximum.accumulate(np.where(~stopped, 0.0, travel_arc))
                    normal_share *= -np.expm1(-(travel_arc - origin) / max(slide.roll_radius_m, 1.0e-9))
                    if roll_fric and obs.scene_bodies:
                        # Measured total power already includes rolling resistance torque work F_n * v * b / R.
                        torque_work = load_eff * trav_eff * roll_fric / max(slide.roll_radius_m, 1.0e-9)
                        torque_frac = np.clip(torque_work / np.maximum(power, 1.0e-15), 0.0, 1.0)
                        normal_share = np.maximum(normal_share, torque_frac)
                if not measured_power or (surface.shape in {"flat_plate", "flat_table"} and not fixture_mass
                                          and surface.support_boundary == "table_resting" and not surface.is_static
                                          and has_load and len(obs.slip_speed_48k) == n):
                    # With both kinematic ports on a mobile panel, split its
                    # metered work using relative rolling and material slip.
                    normal_work = trav_eff * slide.roll_slope
                    normal_share = normal_work / np.maximum(normal_work + slide.mu * slip_48k, 1.e-12)
            apply_pw_share = bool(
                obs.scene_bodies and obs.contact_kd
                and (guided or (rolling and not obs.is_rolling_cascade and obs.primary_geometry_basis != "physical_spec"))
            )
            if is_seam_cross and seam_before is not None:
                # Dual-panel seam: honor per-panel materials/mu/kd and apply plate_work_share symmetrically to BOTH panels!
                before = seam_before
                def unload_patch(field, overlap, panel_plan):
                    # The moving contact port loses coupling to a panel after
                    # the last asperity leaves it. Release its residual traction
                    # at the same contact bandwidth used during loading.
                    samples = np.arange(n)
                    last_touch = np.maximum.accumulate(np.where(overlap > 0., samples, 0))
                    corner = panel_plan.release_corner_hz or panel_plan.cutoff_hz
                    return field*np.exp((-2*math.pi*corner/SR)*(samples-last_touch))

                parts = obs.scene_bodies.get("support", {}).get("bound_parts", ())
                def panel_geometry(mat):
                    dims = next((part["dims_m"] for part in parts
                                 if material_name(part.get("material")) == mat.name), surface.dims_m)
                    return replace(surface, shape="flat_plate", dims_m=dims, wall_thickness_m=dims[2],
                                   material=mat.name, mass_kg=mat.density_kg_m3*math.prod(dims), material_prior=mat)
                m0_name = obs.seam_panel_materials[0] if len(obs.seam_panel_materials) >= 1 else mat_a.name
                m0 = resolve_si_material(m0_name)
                kd0 = obs.seam_panel_kd[0] if len(obs.seam_panel_kd) >= 1 else slide_kd
                panel0 = panel_geometry(m0)
                panel0_plan = PrincipledLayer2.compile_two_body_slide_plan(
                    mov_mat, m0, moving, panel0, seam_mu0,
                    support_table=table, rolling=False, guided=True,
                    contact_kd=kd0, smooth_patch=smooth_patch, edge_contact=edge_contact, preload_n=preload,
                    slider_material=slider_stock(),
                )
                fraction0 = (np.divide(before*seam_mu0, mu_t, out=np.zeros(n), where=mu_t>0)
                             if has_load else before)
                p0_work = power*fraction0*(panel0_plan.plate_work_share if apply_pw_share else 1.)
                if np.any(p0_work > 0.0):
                    friction = self._principled_slide(obs, panel0_plan, speed, p0_work, seed, signed_speed=signed_speed)
                    audio += unload_patch(friction, before, panel0_plan)
                if len(obs.seam_panel_materials) >= 2:
                    m1 = resolve_si_material(obs.seam_panel_materials[1])
                    kd1 = obs.seam_panel_kd[1] if len(obs.seam_panel_kd) >= 2 else slide_kd
                    panel1 = panel_geometry(m1)
                    slide = PrincipledLayer2.compile_two_body_slide_plan(
                        mov_mat, m1, moving, panel1, seam_mu1,
                        support_table=table, rolling=False, guided=True,
                        contact_kd=kd1, smooth_patch=smooth_patch, edge_contact=edge_contact, preload_n=preload,
                        slider_material=slider_stock(),
                    )
                power = power*(1.-fraction0)
            if split < n:
                lower = PrincipledLayer2.compile_two_body_slide_plan(
                    mov_mat, mat_b, moving, b, obs.contact_mu, support_table=table,
                    rolling=rolling, guided=guided, contact_kd=obs.contact_kd)
                upper_drive = np.arange(n) < split
                surfaces = ((slide, power*upper_drive), (lower, power*(~upper_drive)))
            else:
                surfaces = ((slide, power),)
            for surface_plan, work in surfaces:
                if apply_pw_share:
                    work = work * surface_plan.plate_work_share
                if np.any(work > 0.):
                    friction = self._principled_slide(obs, surface_plan, speed, work, seed, normal_share,
                                                      signed_speed=signed_speed)
                    if is_seam_cross:
                        friction = unload_patch(friction, 1.-seam_before, surface_plan)
                    audio += np.where(work > 0., friction, 0.) if rolling else friction
        if guided and rail.get("dims_m") and (rail_loaded or rail_events):
            mat = resolve_si_material(material_name(rail.get("material")) or "steel")
            dims = tuple(sorted(rail["dims_m"], reverse=True))
            geom = BodyGeometrySpec(mat.name, "flat_plate", mat.density_kg_m3*math.prod(dims), dims)
            if rail_events:
                strikes = PrincipledLayer2.compile_two_body_impact_plan(mov_mat, mat, moving, geom, rail_events)
                rail_audio, _, _, pulses, derivatives = self._principled_native(strikes, n, np.ones(n))
                self._radiate_contacts(rail_audio, strikes, pulses, derivatives, seed)
                audio += rail_audio
            if rail_loaded and np.any(rail_work):
                rp = PrincipledLayer2.compile_two_body_slide_plan(mov_mat, mat, moving, geom, rail_mu,
                    contact_kd=params.get("contact_kd"), guided=True, smooth_patch=True, preload_n=preload,
                    slider_material=slider_stock())
                audio += self._principled_slide(replace(obs, load_n_48k=obs.rail_load_n_48k), rp, speed,
                    rail_work*rp.plate_work_share, seed, signed_speed=signed_speed)
        if guided and measured_power:
            credit = self._contact_credit(obs)
            audio = self._budget_pressure(audio, credit)
        meta = {"mechanism": obs.mechanism_kind, "primary_material": obs.primary_material,
                "secondary_material": obs.secondary_material, "slide_surface_material": surface.material,
                "events_count": len(plan.contacts)+len(rail_events)+len(landing_events), "resolved_geometry": resolved,
                "resolved_contact": plan.resolved_contact, "modes_hz_top5": plan.body_b.frequency_hz[:5].tolist(),
                "contact_kd": obs.contact_kd, "tau_c_s": [c.law.tau_c_s for c in plan.contacts]}
        if guided:
            meta["mechanism"] = f"planar_slide_{obs.slide_submode}"
        if "air_column" in plan.body_b.labels:
            column = plan.body_b.labels.index("air_column")
            meta["strike_zones"] = ["inner_floor" if g > 0 else "rim"
                                    for g in plan.body_b.per_event_pickup_gains[:, column]]
        return (GLOBAL_MIC_GAIN*audio).astype(np.float32), meta
