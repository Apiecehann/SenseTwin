"""Joint mechanisms for the acoustic renderer."""
from __future__ import annotations

from .common import *  # noqa: F401,F403
from .common import _CAPTIVE_RELAXATION_S  # noqa: F401


class JointMixin:
    def _call_lugre_c(
        self,
        freqs: list[float],
        rt60s: list[float],
        masses: list[float],
        gains: list[float],
        mat_key: str,
        slip_48k: np.ndarray,
        load_48k: np.ndarray,
        seed: int,
        contact_mu: float,
    ) -> np.ndarray:
        preset = self.lib.get_material(mat_key)
        f_arr = np.ascontiguousarray(freqs, dtype=np.float64)
        rt_arr = np.ascontiguousarray(rt60s, dtype=np.float64)
        m_arr = np.ascontiguousarray(masses, dtype=np.float64)
        g_arr = np.ascontiguousarray(gains, dtype=np.float64)
        vs_arr = np.ascontiguousarray(slip_48k, dtype=np.float64)
        fn_arr = np.ascontiguousarray(load_48k, dtype=np.float64)
        if f_arr.ndim != 1 or rt_arr.ndim != 1 or m_arr.ndim != 1 or g_arr.ndim != 1:
            raise ValueError("LuGre modal arrays must be 1D")
        n_m = len(f_arr)
        if not (len(rt_arr) == len(m_arr) == len(g_arr) == n_m):
            raise ValueError(f"Mismatched LuGre modal lengths: {n_m}, {len(rt_arr)}, {len(m_arr)}, {len(g_arr)}")
        if n_m == 0:
            return np.zeros(len(vs_arr), dtype=np.float64)
        if n_m > 128:
            raise ValueError(f"LuGre modal count {n_m} exceeds native limit 128")
        if vs_arr.ndim != 1 or fn_arr.ndim != 1 or len(vs_arr) != len(fn_arr):
            raise ValueError(f"Mismatched LuGre control arrays: slip={vs_arr.shape}, load={fn_arr.shape}")
        if not (np.all(np.isfinite(f_arr)) and np.all(f_arr > 0.0)
                and np.all(np.isfinite(rt_arr)) and np.all(rt_arr > 0.0)
                and np.all(np.isfinite(m_arr)) and np.all(m_arr > 0.0)
                and np.all(np.isfinite(g_arr))
                and np.all(np.isfinite(vs_arr)) and np.all(np.isfinite(fn_arr))):
            raise ValueError("Non-finite or non-positive values in LuGre native inputs")
        if not math.isfinite(contact_mu) or contact_mu < 0.0:
            raise ValueError(f"Invalid LuGre contact_mu: {contact_mu!r}")
        n = len(vs_arr)
        if n == 0:
            return np.zeros(0, dtype=np.float64)
        # Preserve exact zero friction when contact_mu == 0.
        if contact_mu == 0.0:
            return np.zeros(n, dtype=np.float64)
        out = np.zeros(n, dtype=np.float64)
        mu_static = float(contact_mu * preset.mu_static / preset.mu_dynamic) if contact_mu > 0.0 else 0.0

        rc = self.sdt_so.sdt_pbr_render_lugre_friction(
            f_arr.ctypes.data_as(C.POINTER(C.c_double)),
            rt_arr.ctypes.data_as(C.POINTER(C.c_double)),
            m_arr.ctypes.data_as(C.POINTER(C.c_double)),
            g_arr.ctypes.data_as(C.POINTER(C.c_double)),
            C.c_int(n_m),
            C.c_double(mu_static),
            C.c_double(float(contact_mu)),
            C.c_double(preset.stribeck_v_m_s),
            C.c_double(0.18),
            C.c_double(preset.bristle_stiffness),
            C.c_double(preset.bristle_dissipation),
            C.c_double(preset.lugre_viscosity),
            C.c_double(0.),
            C.c_uint64(seed),
            C.c_double(float(SR)),
            vs_arr.ctypes.data_as(C.POINTER(C.c_double)),
            fn_arr.ctypes.data_as(C.POINTER(C.c_double)),
            out.ctypes.data_as(C.POINTER(C.c_double)),
            C.c_int(n),
        )
        if rc != 0:
            raise RuntimeError(f"sdt_pbr_render_lugre_friction failed with code {rc}")
        return out

    def _render_joint_lugre_and_seal(self, obs: CausalSceneObservation) -> tuple[np.ndarray, dict[str, Any]]:
        n = obs.n_samples
        sub = obs.joint_submode
        if sub in {"wood_drawer", "tape_measure"}:
            tool = "strip" if sub == "tape_measure" else "planar"
            guide = replace(obs, mechanism_kind="planar_guided_slide", slide_submode=tool)
            if sub=="wood_drawer" and obs.specimen_dims_m and len(obs.slip_speed_48k)==n and len(obs.load_n_48k)==n:
                moving = resolve_si_material(obs.primary_material)
                power = obs.contact_mu*obs.load_n_48k*np.abs(obs.slip_speed_48k)
                panel_fraction = obs.contact_mu**2/(1+obs.contact_mu**2)
                if len(obs.power_w_48k)==n:
                    power = np.minimum(power, np.maximum(obs.power_w_48k, 0.))
                rail_work = (1-panel_fraction)*power
                guide = replace(guide, power_w_48k=rail_work)
                signal, meta = self._render_principled_rigid_contact(guide)
                power *= panel_fraction
                combined = signal.astype(np.float64) + GLOBAL_MIC_GAIN*joint_panel_pressure(
                    obs, moving, resolve_si_material(obs.secondary_material), power, SR
                )
                if len(obs.power_w_48k)==n:
                    combined = self._budget_pressure(combined, GLOBAL_MIC_GAIN**2*self._contact_credit(obs))
                signal = (0.95 * np.tanh(combined / 0.95)).astype(np.float32)
            else:
                signal, meta = self._render_principled_rigid_contact(guide)
            meta["mechanism"] = "joint_" + sub
            return np.asarray(signal, dtype=np.float32), meta
        moving = resolve_si_material(obs.primary_material)
        wall = resolve_si_material(obs.secondary_material)
        if sub in {"screw_thread", "mortise_lock"} and len(obs.load_n_48k) == len(obs.slip_speed_48k) == n:
            return self._render_captive_slide(obs, moving, wall)
        y = np.zeros(n)
        name, _ = contact_pair_names(obs.scene_bodies)
        mechanism = obs.scene_bodies.get(name,{})
        if sub == "cantilever_pluck":
            dimensions = obs.beam_dims_m or mechanism.get("beam_dims_m")
            if dimensions:
                length,width,gauge = sorted(dimensions,reverse=True)
                stiffness = mechanism.get("beam_stiffness_n_m")
                if not obs.beam_dims_m and stiffness:
                    length = min(length,(moving.youngs_pa*width*gauge**3/(4*stiffness))**(1/3))
                    dimensions = (length,width,gauge)
                blade_mass = moving.density_kg_m3*length*width*gauge
                # Root compliance transmits shear into the clamp. Convert either force-drive
                # damping (N*s/m) or acceleration-drive damping (s^-1 * blade_mass) cleanly.
                damping = obs.beam_damping_ns_m
                if damping is None:
                    damping = mechanism.get("beam_damping_ns_m")
                if damping is None:
                    accel_damp = mechanism.get("beam_damping_accel_s_inv")
                    damping = float(accel_damp) * blade_mass if accel_damp is not None else 0.0
                beam = PrincipledLayer2.cantilever_bank(moving,dimensions,length,blade_mass,damping)
                y = self._pluck_pressure(obs,beam,moving,length,width,gauge)
                return (.95*np.tanh(GLOBAL_MIC_GAIN*y/.95)).astype(np.float32), {
                    "mechanism":sub,"modes_hz":beam.frequency_hz.tolist(),"free_span_m":length}
            beam = PrincipledLayer2.cantilever_bank(moving,None,obs.support_length_m,obs.mass_kg,obs.contact_kd)
            tip = self._render_modal_impacts(beam,obs.events,n,obs.mass_kg,moving,wall)
            return (.95*np.tanh(.5*tip/.95)).astype(np.float32), {"mechanism":sub,"modes_hz":beam.frequency_hz.tolist()}
        bank = self._fixture_bank(obs, wall)
        if obs.specimen_dims_m:
            dims = obs.specimen_dims_m
            moving = resolve_si_material(material_name(obs.source_body_material) or moving.name)
            if sub == "ratchet_pawl":
                def plate(envelope, mass):
                    length, width, depth = sorted(envelope, reverse=True)
                    gauge = min(depth, mass/(moving.density_kg_m3*length*width))
                    body = BodyGeometrySpec(moving.name, "flat_plate", mass, (length, width, gauge), gauge)
                    modes = PrincipledLayer2.compile_body_resonator(moving, body)
                    # Unresolved tooth position: RMS of sin(m*pi*x/L) sin(n*pi*y/W)
                    # over the plate. Average the normal force across the pawl face.
                    face = sorted(obs.spring_face_dims_m or (0., 0.))[:2]
                    pickup = [.5*np.sinc(m*face[0]/(2*length))*np.sinc(n*face[1]/(2*width))
                              for m, n, _ in PrincipledLayer2._table_modes(moving, body)]
                    return replace(modes, per_event_pickup_gains=np.asarray([pickup]))

                base_mass = float((mechanism.get("rigid_body_masses_kg") or {}).get("base") or obs.mass_kg)
                source = plate(dims, base_mass)
                bank = self._captive_bank(bank)
                travel = (mechanism.get("joint_links") or {}).get("travel") or {}
                if travel.get("dims_m") and travel.get("mass_kg"):
                    # The rail and fixture react together against the carriage.
                    rail = self._captive_bank(source)
                    bank = PrincipledLayer2.ModalBank(
                        np.r_[rail.frequency_hz, bank.frequency_hz], np.r_[rail.rt60_s, bank.rt60_s],
                        np.r_[rail.mass_kg, bank.mass_kg], np.r_[rail.gain_rad, bank.gain_rad],
                        np.column_stack((rail.per_event_pickup_gains, bank.per_event_pickup_gains)),
                        rail.labels + bank.labels, np.r_[rail.loss_eta, bank.loss_eta])
                    source = plate(travel["dims_m"], travel["mass_kg"])
                source = self._captive_bank(source, obs.spring_damping_ns_m or 0., obs.spring_stiffness_n_m or 0.)
            else:
                shape = "flat_plate" if obs.primary_shape == "flat_plate" else "solid_block"
                body = BodyGeometrySpec(moving.name, shape, obs.mass_kg, dims)
                source = PrincipledLayer2.compile_body_resonator(moving, body)
            # Both contact ports receive the same impulse. Their opposite
            # tractions drive their respective modal masses and radiation.
            bank = PrincipledLayer2.ModalBank(np.r_[source.frequency_hz,bank.frequency_hz],
                    np.r_[source.rt60_s,bank.rt60_s],np.r_[source.mass_kg,bank.mass_kg],
                    np.r_[source.gain_rad,bank.gain_rad],
                    np.column_stack((-source.per_event_pickup_gains,bank.per_event_pickup_gains)),
                    source.labels+bank.labels,np.r_[source.loss_eta,bank.loss_eta])
        captive = sub in {"spring_latch", "interference_plug", "ratchet_pawl", "cork_bottle"}
        if sub == "ratchet_pawl" and not obs.specimen_dims_m:
            bank = self._captive_bank(bank, obs.spring_damping_ns_m or 0., obs.spring_stiffness_n_m or 0.)
        elif sub in {"spring_latch", "interference_plug", "cork_bottle", "screw_thread", "mortise_lock"}:
            bank = self._captive_bank(bank, obs.spring_damping_ns_m or 0.)
        metered_joint = sub in {"hinge","screw_thread","mortise_lock"} and len(obs.power_w_48k)==n
        if metered_joint:
            work = np.maximum(obs.power_w_48k, 0.)
            if sub == "hinge" and len(obs.load_n_48k)==len(obs.slip_speed_48k)==n:
                work = np.minimum(work, obs.contact_mu*obs.load_n_48k*abs(obs.slip_speed_48k))
        elif len(obs.load_n_48k)==len(obs.slip_speed_48k)==n:
            work = obs.contact_mu*obs.load_n_48k*abs(obs.slip_speed_48k)
        if captive and len(obs.power_w_48k) == n and len(obs.load_n_48k) == len(obs.slip_speed_48k) == n:
            work = np.minimum(work, obs.power_w_48k)
        if sub == "spring_latch":
            if len(obs.travel_speed_48k) == n and obs.spring_face_dims_m:
                # Changing displaced volume drives a compact baffled piston.
                # The dashpot limits acceleration on its mechanical m/c time.
                area = math.prod(sorted(obs.spring_face_dims_m)[:2])
                mass = obs.spring_moving_mass_kg or obs.mass_kg
                stiffness = obs.spring_stiffness_n_m or 0.
                resistance = math.sqrt(mass*stiffness) + (obs.spring_damping_ns_m or 0.)
                pole = math.exp(-resistance/(mass*SR))
                accel = lfilter([(1-pole)*SR, -(1-pole)*SR], [1., -pole], obs.travel_speed_48k)
                y += GLOBAL_MIC_GAIN*PrincipledLayer2.RHO_AIR*area*accel/(2*math.pi)
            if len(obs.angular_speed_48k) == n and np.any(obs.angular_speed_48k):
                # Rotation gives actual tangential travel at the lid bearing.
                radius = bearing_radius(mechanism, obs.mass_kg, moving)
                bearing = replace(obs, slip_speed_48k=radius*obs.angular_speed_48k)
                y += GLOBAL_MIC_GAIN*compliant_rubbing(bearing, moving, obs.power_w_48k, SR, obs.seed)
        elif len(obs.load_n_48k)==len(obs.slip_speed_48k)==n and (metered_joint or np.any(obs.load_n_48k*obs.slip_speed_48k)):
            # Roughness changes the bristle preload as the bearing traverses
            # the measured geometry. SDT supplies velocity at the moving port.
            mech_default = {"hinge":"lubricated_hinge_bearing", "cork_bottle":"cork"}.get(sub,"copper_spring")
            if sub == "ratchet_pawl" and obs.primary_material and obs.primary_material != "wood_medium":
                key = obs.primary_material
            else:
                key = mech_default
            journal = resolve_si_material(key)
            radius = obs.joint_radius_m if obs.joint_radius_m is not None else (bearing_radius(mechanism,obs.mass_kg,journal) if sub=="hinge" else obs.char_length_m/2)
            if radius <= 0 or not math.isfinite(radius):
                raise ValueError("Invalid joint radius")
            spacing = math.sqrt(radius*journal.surface_roughness_m)
            width = min((obs.specimen_dims_m or (radius,))[:2])
            rough = patch_excitation(obs.slip_speed_48k,spacing,width,SR,obs.seed)
            if sub == "cork_bottle":
                # The net neck preload averages independent cells around
                # the seal circumference. Their forces add in variance.
                rough /= math.sqrt(max(1.,2*math.pi*obs.neck_radius_m/spacing))
            preload = obs.load_n_48k*np.maximum(0.,1+math.sqrt(spacing/radius)*rough)
            if len(bank.frequency_hz):
                # Cap modes passed to SDT LuGre at its native 128-mode ceiling using strongest modes.
                if len(bank.frequency_hz) > 128:
                    idx128 = np.argsort(np.abs(bank.per_event_pickup_gains[0]) * bank.gain_rad)[::-1][:128]
                    idx128 = np.sort(idx128)
                    lg_f, lg_rt, lg_m, lg_g = (
                        bank.frequency_hz[idx128], bank.rt60_s[idx128],
                        bank.mass_kg[idx128], np.abs(bank.per_event_pickup_gains[0, idx128]),
                    )
                else:
                    lg_f, lg_rt, lg_m, lg_g = (
                        bank.frequency_hz, bank.rt60_s, bank.mass_kg, np.abs(bank.per_event_pickup_gains[0])
                    )
                if sub == "hinge" and obs.specimen_dims_m:
                    # LuGre uses journal displacement r*theta. Refer each
                    # rotational inertia I=M*L?/3 to that coordinate as I/r?.
                    # The tangential force then does exactly (F*r)*dtheta work.
                    gyration = max(obs.specimen_dims_m)/math.sqrt(3)
                    lg_m = lg_m*(gyration/radius)**2
                vel = self._call_lugre_c(freqs=lg_f, rt60s=lg_rt, masses=lg_m,
                                         gains=lg_g, mat_key=key,
                                         slip_48k=obs.slip_speed_48k, load_48k=preload,
                                         contact_mu=obs.contact_mu, seed=obs.seed)
                y += self._mount_pressure(vel,obs,radius)
                if obs.specimen_dims_m or obs.support_dims_m:
                    # Normal work on the opposing summit slopes is radiated
                    # locally even when the mounting panel scarcely moves.
                    normal = work*(journal.surface_roughness_m/spacing)**2
                    y += GLOBAL_MIC_GAIN*compliant_rubbing(obs,journal,normal,SR,obs.seed)
            else:
                # All elastic eigenfrequencies can lie above the audio band
                # for short stock. The moving contact still radiates locally.
                y += GLOBAL_MIC_GAIN*compliant_rubbing(obs,moving,work,SR,obs.seed)
        elif len(obs.power_w_48k)==n:
            y += GLOBAL_MIC_GAIN*compliant_rubbing(obs,moving,obs.power_w_48k,SR,obs.seed)
        # A compliant seal loads the neck through its pore frame. Its
        # separate release into the air column is modeled below.
        # Open pawl teeth and tape spools radiate through their direct contact
        # and modal paths rather than an enclosed sliding housing panel.
        if (not captive and sub != "tape_measure" and len(obs.slip_speed_48k) == n
                and (obs.specimen_dims_m or obs.support_dims_m)
                and (metered_joint or len(obs.load_n_48k)==n)):
            housing = resolve_si_material(material_name(obs.source_body_material) or moving.name)
            y += GLOBAL_MIC_GAIN*joint_panel_pressure(obs,housing,wall,work,SR)
        if metered_joint:
            # Reserve the discrete-event credit for the impact renderer.
            y = self._budget_pressure(y, GLOBAL_MIC_GAIN**2*work*(PrincipledLayer2.AIR_IMPEDANCE/(2*math.pi)))
        events = obs.events
        if sub == "cork_bottle":
            # Released air drives both the neck slug and the finite cavity.
            # Partition by the two acoustic compliances at the seal.
            area = math.pi*obs.neck_radius_m**2
            neck = obs.neck_length_m+1.7*obs.neck_radius_m
            volume = obs.cavity_volume_m3
            f = PrincipledLayer2.C_AIR/(2*math.pi)*math.sqrt(area/(neck*volume))
            ka = 2*math.pi*f*obs.neck_radius_m/PrincipledLayer2.C_AIR
            air_share = area*neck/(volume+area*neck)
            events = []
            clip_end = min(obs.duration_s, n / float(SR))
            for event in obs.events:
                if event.event_role != "cork_pop":
                    events.append(event)
                    continue
                events.append(replace(event,energy_j=event.energy_j*(1-air_share)))
                if not (0.0 <= event.time_s < clip_end) or event.energy_j <= 0.0:
                    continue
                at = min(n - 1, int(round(SR*event.time_s)))
                if 0 <= at < n:
                    t = np.arange(n-at)/SR
                    energy = event.energy_j*air_share
                    rho = PrincipledLayer2.RHO_AIR
                    sound = PrincipledLayer2.C_AIR
                    jet_speed = math.sqrt(2*energy/(rho*area*neck))
                    radiation = ka**2/2
                    viscothermal = math.sqrt(1.5e-5/(math.pi*f))/obs.neck_radius_m
                    flow_loss = jet_speed/sound
                    loss = math.pi*f*(radiation+viscothermal+flow_loss)
                    pulse = np.exp(-loss*t)*np.sin(2*math.pi*f*t)
                    norm = (2*math.pi*f)**2/(4*loss*(loss**2+(2*math.pi*f)**2))
                    # Plane-wave energy transmission at the abrupt area change
                    # between the cavity and its neck, Z_volume = rho*c/area.
                    cavity_area = volume/obs.vessel_height_m
                    ratio = area/cavity_area
                    wave_share = 4*ratio/(1+ratio)**2
                    ring_share = (1-wave_share)*radiation/(radiation+viscothermal+flow_loss)
                    gain = GLOBAL_MIC_GAIN*obs.seal_pressure_scale*math.sqrt(
                        energy*PrincipledLayer2.AIR_IMPEDANCE/(4*math.pi))
                    y[at:] += gain*math.sqrt(ring_share/norm)*pulse
                    # The initial compression and its reflection are separated
                    # by the acoustic round trip along the open neck.
                    width = max(3,round(SR*2*neck/sound))
                    front = np.sin(2*math.pi*(np.arange(width)+.5)/width)
                    front *= math.sqrt(wave_share*SR)/np.linalg.norm(front)
                    size = min(width,n-at)
                    y[at:at+size] += gain*front[:size]
        spring = mechanism.get("spring_dims_m")
        mass = obs.mass_kg
        if sub == "ratchet_pawl" and obs.spring_moving_mass_kg:
            mass = obs.spring_moving_mass_kg
        elif spring:
            # Only the local portion of the actuator travels with the spring.
            mass = min(mass, moving.density_kg_m3*math.prod(spring))
        if sub == "mortise_lock" and obs.specimen_dims_m and events:
            # At a seated stop the opposite impulse excites the housing. The
            # reduced-mass transfer bounds the share of the released work.
            length,width,_ = sorted(obs.specimen_dims_m,reverse=True)
            gauge = min(min(obs.specimen_dims_m),obs.mass_kg/(moving.density_kg_m3*length*width))
            flex = gauge*moving.wave_speed_m_s/math.sqrt(12*(1-moving.poisson**2))
            f = math.pi*flex*(length**-2+width**-2)/2
            f = min(f,SR/8)
            panel_mass = moving.density_kg_m3*length*width*gauge/4
            transfer = 4*mass*panel_mass/(mass+panel_mass)**2
            efficiency = panel_radiation(moving,(length,width,gauge),obs.mass_kg,f)
            impulse_j = np.zeros(n)
            clip_end = min(obs.duration_s, n / float(SR))
            for ev in events:
                if not (0.0 <= ev.time_s < clip_end) or ev.energy_j <= 0.0:
                    continue
                at = min(n - 1, int(round(ev.time_s * SR)))
                impulse_j[at] += float(ev.energy_j) * transfer
            impulse = np.sqrt(SR * impulse_j)
            y += GLOBAL_MIC_GAIN*math.sqrt(PrincipledLayer2.AIR_IMPEDANCE*efficiency/(2*math.pi))*band_filter(
                impulse,(max(20.,f/2),max(80.,2*f)),SR)
            events = [replace(ev,energy_j=ev.energy_j*(1-transfer)) for ev in events]
        if sub == "spring_latch" and "item" in obs.scene_bodies:
            item = obs.scene_bodies["item"]
            seats = [e for e in events if e.event_role == "item_seat"]
            if seats:
                events = [e for e in events if e.event_role != "item_seat"]
                item_material = resolve_si_material(material_name(item.get("material")) or wall.name)
                y += self._render_modal_impacts(bank, seats, n, item["mass_kg"], item_material, wall)
        if sub in {"spring_latch", "interference_plug"} and obs.specimen_dims_m and events:
            # Each body has a finite mobility at the seat. The opposite
            # impulse transfers the reduced-mass share into the housing.
            mass = obs.spring_moving_mass_kg or mass
            face = obs.support_dims_m if sub == "interference_plug" else obs.specimen_dims_m
            housing_mass = obs.target_mass_kg if sub == "interference_plug" else obs.mass_kg
            housing_mass = housing_mass or mass
            panel_mass = housing_mass/4
            transfer = 4*mass*panel_mass/(mass+panel_mass)**2
            # A moving piston in a baffle radiates rho*A*acceleration/(2*pi*r).
            # Average the retarded wave across the face and subtract its actual
            # acoustic work before distributing the residual to flexural modes.
            residual = []
            for event in events:
                at = round(SR*event.time_s)
                if not (obs.spring_face_dims_m and 0 <= at < n and event.energy_j > 0):
                    residual.append(event)
                    continue
                sides = sorted(obs.spring_face_dims_m)
                area = sides[0]*sides[1]
                count = max(2, math.ceil(SR*(event.tau_c_s or 0.)))
                front = np.sin(math.pi*(np.arange(count)+.5)/count)
                transit = max(1, math.ceil(2*SR*math.sqrt(area/math.pi)/PrincipledLayer2.C_AIR))
                front = np.convolve(front, np.ones(transit))
                front *= SR/front.sum()
                delta_v = math.sqrt(2*event.energy_j/mass)
                front *= PrincipledLayer2.RHO_AIR*area*delta_v/(2*math.pi)
                radiated = (2*math.pi/PrincipledLayer2.AIR_IMPEDANCE)*np.dot(front, front)/SR
                if radiated > event.energy_j:
                    front *= math.sqrt(event.energy_j/radiated)
                size = min(len(front), n-at)
                y[at:at+size] += GLOBAL_MIC_GAIN*front[:size]
                residual.append(replace(event, energy_j=max(0., event.energy_j-radiated)))
            events = residual
            y += self._seated_face(events, n, face or obs.specimen_dims_m, housing_mass,
                                   wall, obs.spring_damping_ns_m or 0., transfer)
            if obs.spring_face_dims_m:
                y += self._seated_face(events, n, obs.spring_face_dims_m, mass, moving,
                                       obs.spring_damping_ns_m or 0., 1-transfer)
            events = [] if obs.spring_face_dims_m else [replace(e, energy_j=e.energy_j*(1-transfer)) for e in events]
        impacts = self._render_modal_impacts(bank,events,n,mass,moving,wall)
        if sub == "ratchet_pawl" and obs.specimen_dims_m:
            # Hertz strain energy divides in proportion to contact compliance.
            # Only the seat-side work excites the carriage and its supports.
            pawl = resolve_si_material(obs.primary_material)
            pawl_compliance = (1-pawl.poisson**2)/pawl.contact_modulus_pa
            seat_compliance = (1-moving.poisson**2)/moving.contact_modulus_pa
            seat_share = seat_compliance/(seat_compliance+pawl_compliance)
            y = limit_deformation_work(y+math.sqrt(seat_share)*impacts, obs, SR, GLOBAL_MIC_GAIN)
        else:
            y += impacts
        if sub in {"spring_latch", "interference_plug"} and len(obs.power_w_48k)==n:
            y = self._budget_pressure(y, GLOBAL_MIC_GAIN**2*self._contact_credit(obs))
            return y.astype(np.float32), {"mechanism":"joint_"+sub, "events_count":len(obs.events),
                                         "modes_hz":bank.frequency_hz.tolist()}
        if metered_joint:
            y = self._budget_pressure(y, GLOBAL_MIC_GAIN**2*self._contact_credit(obs))
        return (.84*np.tanh(y/.84)).astype(np.float32), {"mechanism":"joint_"+sub,
                "events_count":len(events),"modes_hz":bank.frequency_hz.tolist()}

    @staticmethod
    def _seated_face(events, n, dims, mass, material, dashpot, share):
        """Unit-impulse bending response with separate air and support losses."""
        length, width, depth = sorted(dims, reverse=True)
        gauge = min(depth, mass/(material.density_kg_m3*length*width))
        modal_mass = material.density_kg_m3*length*width*gauge/4
        flex = gauge*material.wave_speed_m_s/math.sqrt(12*(1-material.poisson**2))
        hz = math.pi*flex*(length**-2+width**-2)/2
        out = np.zeros(n)
        if hz >= SR/2 or share <= 0:
            return out
        area = length*width/4
        ka2 = (2*math.pi*hz/PrincipledLayer2.C_AIR)**2*area/math.pi
        radiation = PrincipledLayer2.AIR_IMPEDANCE*area*ka2/(1+ka2)
        intrinsic = 2*math.pi*hz*modal_mass*material.loss_factor_eta*(hz/250)**material.eta_freq_exp
        resistance = radiation + intrinsic + dashpot + 2*modal_mass/_CAPTIVE_RELAXATION_S
        gamma = resistance/(2*modal_mass)
        t = np.arange(max(2, math.ceil(SR*math.log(1000.)/gamma)))/SR
        ring = np.exp(-gamma*t)*np.sin(2*math.pi*hz*t)
        ring /= np.linalg.norm(ring)
        for event in events:
            at = round(event.time_s*SR)
            if not (0 <= at < n and event.energy_j > 0):
                continue
            count = max(2, math.ceil(SR*(event.tau_c_s or 0.)))
            front = np.sin(math.pi*(np.arange(count)+.5)/count)
            pulse = np.convolve(ring, front/front.sum())
            size = min(n-at, len(pulse))
            power = SR*event.energy_j*share*radiation/resistance
            out[at:at+size] += (GLOBAL_MIC_GAIN*math.sqrt(power*PrincipledLayer2.AIR_IMPEDANCE/(2*math.pi))
                                *pulse[:size])
        return out

    @staticmethod
    def _pluck_pressure(obs, bank, material, length, width, gauge):
        """Release the static tip deflection into clamped-free bending modes and release front."""
        y = np.zeros(obs.n_samples)
        omega = 2*math.pi*bank.frequency_hz
        has_modes = len(omega) > 0
        if has_modes:
            compliance = 1/(bank.mass_kg*omega**2)
            share = compliance/compliance.sum()
            kw = omega*width/PrincipledLayer2.C_AIR
            pickup = bank.gain_rad*kw/np.sqrt(1+kw**2)
            bench = resolve_si_material(obs.table_material or "hardwood")
            a,b,h = obs.table_dims_m or (obs.support_length_m,obs.support_length_m,width)
            flex = h*bench.wave_speed_m_s/math.sqrt(12*(1-bench.poisson**2))
            impedance = 8*bench.density_kg_m3*h*flex
            beta = length*np.sqrt(omega/(gauge*material.wave_speed_m_s/math.sqrt(12)))
            root_ratio = 4*(np.sinh(beta)-np.sin(beta))/(beta*(np.cosh(beta)+np.cos(beta)))
            force_per_speed = bank.mass_kg*omega*root_ratio
            root_loss = force_per_speed**2/impedance
            bench_efficiency = np.array([panel_radiation(bench,(a,b,h),bench.density_kg_m3*a*b*h,f)
                                         for f in bank.frequency_hz])
            mount_gain = np.sqrt(PrincipledLayer2.AIR_IMPEDANCE*root_loss*bench_efficiency/(2*math.pi))
            if obs.specimen_dims_m:
                u,v,_ = sorted(obs.specimen_dims_m,reverse=True)
                thickness = min(obs.specimen_dims_m[2],obs.mass_kg/(material.density_kg_m3*u*v))
                flex_base = thickness*material.wave_speed_m_s/math.sqrt(12*(1-material.poisson**2))
                base_f = math.pi*flex_base*(u**-2+v**-2)/2
                base_z = 8*material.density_kg_m3*thickness*flex_base
                base_loss = force_per_speed**2/(base_z*(1+(base_f/bank.frequency_hz)**2))
                base_eff = np.array([panel_radiation(material,(u,v,thickness),obs.mass_kg,f)
                                     for f in bank.frequency_hz])
                mount_gain = np.hypot(mount_gain,np.sqrt(PrincipledLayer2.AIR_IMPEDANCE*base_loss*base_eff/(2*math.pi)))
                root_loss += base_loss
            pickup = np.hypot(pickup,mount_gain)
            decay = math.log(1000)/bank.rt60_s + root_loss/(2*bank.mass_kg)
        stiffness = material.youngs_pa*width*gauge**3/(4*length**3)
        clip_end = min(obs.duration_s, len(y) / float(SR))
        for event in obs.events:
            if not (0.0 <= event.time_s < clip_end) or event.energy_j <= 0.0:
                continue
            at = min(len(y) - 1, int(round(event.time_s * SR)))
            t = np.arange(len(y)-at)/SR
            force = math.sqrt(2*stiffness*event.energy_j)
            if has_modes:
                tip_work = obs.contact_mu**2/(1+obs.contact_mu**2)
                wavenumber = np.sqrt(omega/(gauge*material.wave_speed_m_s/math.sqrt(12)))
                footprint = min(width,length)*np.sinc(wavenumber*width/(2*math.pi))
                impulse_share = footprint**2/bank.mass_kg
                weights = (1-tip_work)*share + tip_work*impulse_share/impulse_share.sum()
                pressure = np.sqrt(2*event.energy_j*weights/bank.mass_kg)*pickup
                for w,rate,amplitude in zip(omega,decay,pressure):
                    y[at:] += amplitude*np.sin(w*t)*np.exp(-rate*t)
            # Independent fingertip/root release front runs even if all bending modes exceed 20 kHz.
            flex = gauge*material.wave_speed_m_s/math.sqrt(12)
            duration = max(3.0 / SR, length*width/(math.pi*flex))
            nt = max(3, round(duration*SR))
            front = np.sin(2*math.pi*(np.arange(nt)+.5)/nt)
            n_seg = min(nt, len(y)-at)
            y[at:at+n_seg] += force*front[:n_seg]/(4*math.pi*PrincipledLayer2.C_AIR*duration)
        return y

    @staticmethod
    def _fixture_bank(obs, material):
        dims = obs.support_dims_m
        if dims is None:
            length = obs.support_length_m
            width = length/math.sqrt(2)
            dims = (length,width,(obs.target_mass_kg or obs.mass_kg)/(material.density_kg_m3*length*width))
        mass = obs.target_mass_kg or material.density_kg_m3*math.prod(dims)
        panel = BodyGeometrySpec(material.name,"flat_plate",mass,dims,dims[2],"table_resting")
        nodes, weights = np.polynomial.legendre.leggauss(5)
        points = [(x*dims[0]/2,y*dims[1]/2,0.) for x in nodes for y in nodes]
        bank = PrincipledLayer2.compile_body_resonator(material,panel,strike_points=points)
        mean_square = np.outer(weights,weights).ravel() @ (bank.per_event_pickup_gains**2)/4
        bank = replace(bank,per_event_pickup_gains=np.sqrt(mean_square)[None,:])
        load = obs.contact_kd or 0.
        if obs.mechanism_kind=="joint_lugre_and_seal":
            h = dims[2]
            impedance = 8*h*h*math.sqrt(material.density_kg_m3*material.youngs_pa/(12*(1-material.poisson**2)))
            radius = min(obs.specimen_dims_m or (obs.char_length_m,))/2
            modulus = PrincipledLayer2.reduced_modulus(resolve_si_material(obs.primary_material),material)
            stiffness = (6*modulus**2*radius*obs.mass_kg*9.81)**(1/3)
            load += impedance/(1+(2*math.pi*bank.frequency_hz*impedance/stiffness)**2)
        loss = load/(2*bank.mass_kg)
        rt_new = math.log(1000)/(math.log(1000)/bank.rt60_s+loss)
        eta_new = np.log(1000.0)/(math.pi*bank.frequency_hz*rt_new) if len(bank.frequency_hz) else bank.loss_eta
        return replace(bank, rt60_s=rt_new, loss_eta=eta_new)
