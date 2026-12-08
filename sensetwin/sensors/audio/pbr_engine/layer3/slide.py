"""Slide mechanisms for the acoustic renderer."""
from __future__ import annotations

from .common import *  # noqa: F401,F403
from .common import _CAPTIVE_RELAXATION_S  # noqa: F401


class SlideMixin:
    def _spatial_slide(self, obs, plan, speed, power, travel, seed):
        load = obs.load_n_48k if len(obs.load_n_48k) == len(speed) else plan.reference_load_n
        patch = np.minimum(plan.footprint_width_m/2,
                           plan.hertz_m_per_cuberoot_n*np.cbrt(np.maximum(load, 0.)))
        width = sorted(obs.specimen_dims_m)[1] if obs.specimen_dims_m else plan.footprint_width_m
        tool = obs.scene_bodies.get(contact_pair_names(obs.scene_bodies)[0], {})
        if obs.slide_submode in {"stylus", "ridged_scrape"} or obs.primary_shape == "solid_sphere":
            width = 2*plan.hertz_m_per_cuberoot_n*plan.reference_load_n**(1/3)
        elif obs.primary_shape == "solid_cylinder":
            width = 2*(obs.primary_radius_m or width/2)
        # A blade spans the board across its edge. Its gauge sets the contact
        # radius along travel, while its transverse span sets the aperture.
        tracks = np.maximum(1., width/plan.correlation_m)
        if tool.get("bristle_count"):
            tracks = np.minimum(tracks, tool["bristle_count"])
        renewal = spatial_renewal(travel, plan.correlation_m, tracks, SR, speed, seed)
        # Across a rough face, independent microcontacts share the normal
        # force. Their Hertz radii scale with the cube root of load per track.
        aperture = 2*patch/np.cbrt(tracks)
        length = np.hypot(plan.correlation_m, aperture)
        cutoff = np.minimum(plan.cutoff_hz, speed/np.maximum(length, 1.e-12))
        slope = np.zeros_like(travel)
        curvature = np.zeros_like(travel)
        profiles = plan.surface_profiles or ((plan.strip, 1., plan.correlation_m),)
        norm = math.sqrt(sum(weight**2 for _, weight, _ in profiles))
        for index, (strip, weight, correlation) in enumerate(profiles):
            face_seed = zlib.crc32(str(index).encode(), seed)
            height_slope, bending = self.lib.spatial_profile(strip, travel, aperture, face_seed, correlation)
            slope += weight/norm*height_slope
            curvature += weight/norm*bending
        drive = np.sqrt(power)
        # A compact fluctuating contact cannot radiate a static surface slope.
        # The baffled face becomes efficient at ka ~ 1.
        radiation_corner = PrincipledLayer2.C_AIR/(2*math.pi*max(width/2, .001))
        radiation = butter(1, min(radiation_corner, .45*SR), btype="highpass", fs=SR, output="sos")
        dipole = radiation
        if obs.primary_shape == "flat_plate" and obs.primary_radius_m and obs.primary_dims_m:
            # A line load spans many tracks, but its two opposed traction
            # fields cancel over a narrower area than a square rubbing face.
            # Use the area-equivalent radius of the elliptical loaded edge.
            edge_radius = math.sqrt(width*min(obs.primary_dims_m))/2
            edge_corner = PrincipledLayer2.C_AIR/(2*math.pi*edge_radius)
            dipole = butter(1, min(edge_corner, .45*SR), btype="highpass", fs=SR, output="sos")
        diffuse = patch_traction(renewal*drive, cutoff, SR)
        # At fixed speed the time derivative of surface slope is proportional
        # to its spatial curvature. A common profile adds across tracks while
        # statistically independent summit pulses add in variance.
        compact = butter(1, min(radiation_corner, .45*SR), fs=SR, output="sos")
        velocity = np.diff(travel, prepend=0.)*SR
        # d(slope)/dt is measured in inverse seconds. The compact face time
        # constant converts it to the dimensionless direct pressure drive.
        profile = curvature*velocity/(2*math.pi*radiation_corner)
        near_field = (np.sqrt(tracks)*profile*drive + diffuse)/np.sqrt(1+tracks)
        # Opposite contact tractions form a compact dipole. The far field
        # loses one additional order at low ka through spatial cancellation.
        direct = sosfilt(np.vstack((compact, radiation, dipole)), near_field)
        # Structural modes integrate the two opposite forces. The bandwidth
        # of the forcing enters once, upstream of the resonators.
        exc = slope*drive/math.sqrt(2)
        # Elastic strain releases locally. The fraction coherent across a
        # summit falls as the loaded aperture exceeds its roughness height.
        coherent = plan.roughness_m / np.hypot(plan.roughness_m, aperture)
        impulses = renewal*drive*np.sqrt(coherent/2)
        # Local elastic release lasts one summit collision. Its repetition
        # rate follows travel even when the structural ring is much faster.
        # A summit of curvature ell^2/sigma bears its share of the load.
        # Its passage under traction and its elastic unloading both take
        # finite time. A compliant summit cannot snap faster than either.
        contact_length = min(width, plan.footprint_width_m)
        contacts = tracks*max(1., contact_length/plan.correlation_m)
        summit = plan.summit_hertz_m_per_cuberoot_n*np.cbrt(np.maximum(load, 0.)/contacts)
        passage = speed/np.maximum(2*summit, 1.e-12)
        release = plan.release_corner_hz*passage/np.hypot(plan.release_corner_hz, passage)
        # A finite contact supplies band-limited traction. Applying its
        # transfer to the signal also attenuates off-resonance forcing.
        contact_filter = butter(2, min(.45*SR, plan.cutoff_hz), fs=SR, output="sos")
        exc = sosfilt(contact_filter, exc)
        # Local junction releases can excite a high free mode even if the
        # load cell cannot follow it. Their own release corner enters below.
        # At one metre the compact source radiates volume acceleration.
        # Apply each body's piston radiation impedance to its modal velocity.
        def modal_pressure(bank, radius):
            corner = PrincipledLayer2.C_AIR/(2*math.pi*max(radius, .001))
            air = butter(1, min(corner, .45*SR), btype="highpass", fs=SR, output="sos")
            # Separate modes accumulate independent power. Coincident modes
            # driven by the same impulse retain their pressure cross terms.
            junctions = impulses*modal_overlap_factor(bank)
            return sosfilt(air, traction_modes(bank, exc, junctions, release, SR))

        body = (math.sqrt(1-plan.slider_share)*modal_pressure(plan.receiver, plan.baffle_radius_m)
                - math.sqrt(plan.slider_share)*modal_pressure(plan.slider, plan.footprint_width_m/2))
        # Calibrate the delivered branch powers after their complete transfer
        # functions. Running integrals depend only on work delivered so far.
        # A finite observation bandwidth spans several cycles of the lowest
        # structural mode and avoids following individual pressure oscillations.
        modes = np.r_[plan.receiver.frequency_hz, plan.slider.frequency_hz]
        cutoff_env = min(np.min(modes, initial=plan.cutoff_hz), plan.cutoff_hz)
        alpha = -math.expm1(-min(cutoff_env, 1/0.02)/SR)
        def mean_square(values):
            return lfilter([alpha], [1., alpha-1.], values)
        reference = mean_square(power)
        active_index = np.maximum.accumulate(np.where(power > 0, np.arange(len(power)), 0))
        def calibrated(field, share):
            energy = mean_square(field**2)
            gain = np.sqrt(np.divide(reference, energy, out=np.zeros_like(power),
                                     where=energy > np.finfo(float).eps*reference))
            return field*gain[active_index]*(plan.pressure_per_sqrt_w*math.sqrt(share))

        texture = calibrated(direct, (1-plan.click_share)*(1-plan.structural_share))
        modal = calibrated(body, (1-plan.click_share)*plan.structural_share)
        edge = butter(2, min(.45*SR, plan.click_corner_hz), fs=SR, output="sos")
        pulse = calibrated(sosfilt(radiation, sosfilt(edge, np.diff(renewal*drive, prepend=0.))), plan.click_share)
        pressure = texture + modal + pulse
        # Coherent cross terms can overdraw the three statistical allocations.
        # Credit the radiative fraction of Coulomb work at its arrival sample.
        available = min(plan.pressure_per_sqrt_w**2, PrincipledLayer2.AIR_IMPEDANCE/(2*math.pi))*power
        return self._budget_pressure(pressure, available)

    def _principled_slide(self, obs, plan, speed, power, seed, normal_share=None, signed_speed=None):
        n = len(power)
        travel = np.cumsum(signed_speed if signed_speed is not None and len(signed_speed) == n else speed)/SR
        if plan.slider is not None:
            return self._spatial_slide(obs, plan, speed, power, travel, seed)
        grain = self.lib.eval_scrape_grain_envelope(plan.strip, travel, seed, plan.grain_depth)
        if (obs.mechanism_kind in {"planar_guided_slide","curved_track_roll","heavy_disc_precession"} or
                (obs.mechanism_kind=="solid_sphere_roll_collide" and obs.scene_bodies
                 and obs.primary_geometry_basis!="physical_spec")):
            # Consume closed Layer 2 correlation spacing & contact parameters read-only.
            spacing = plan.roughness_m/max(plan.bump_slope, np.finfo(float).eps)
            pore = max(resolve_si_material(obs.primary_material).porosity_fibrous,
                       resolve_si_material(obs.secondary_material).porosity_fibrous)
            corr = plan.correlation_m if plan.correlation_m > 0.0 else spacing * (1.0 - pore)
            noise = asperity_excitation(speed, corr, SR, seed)
        else:
            noise = np.random.default_rng(seed).standard_normal(n)
        lp = butter(4, min(plan.cutoff_hz, 0.45 * SR), fs=SR, output="sos")
        if plan.pressure_corner_hz > 0.0 and plan.pressure_corner_hz < 0.45 * SR:
            # Radiation from a fluctuating normal contact follows velocity
            # change. The finite patch bounds its acceleration bandwidth.
            hp = butter(1, plan.pressure_corner_hz, btype="highpass", fs=SR, output="sos")
            lp = np.vstack((lp, hp))
        # Unit noise-power calibration of the fixed filter is independent of the clip.
        impulse = np.zeros(max(64, math.ceil(10*SR/max(plan.cutoff_hz, 1.0))))
        impulse[0] = 1
        tex_norm = float(np.linalg.norm(sosfilt(lp, impulse)))
        tex = sosfilt(lp, noise) / max(tex_norm, 1.0e-15)
        drive = np.sqrt(power*np.maximum(grain, 0.))
        body = np.zeros(n)
        # Consume compiled receiver bank read-only (dashpot loading already closed in Layer 2).
        bank = plan.receiver
        weights = bank.gain_rad/np.sqrt(1+(bank.frequency_hz/max(plan.cutoff_hz, 1.0))**8)
        norm = max(float(np.sum(weights)), 1.e-15)
        exc_drive = noise * drive
        for hz, rt, gain in zip(bank.frequency_hz, bank.rt60_s, weights):
            if not (0.0 < hz < 0.495 * SR) or not (math.isfinite(rt) and rt > 0.0):
                continue
            # Unconditionally stable all-pass-derived modal bandpass: poles strictly at r*exp(+-j*w0),
            # |z| = r < 1 guaranteed across ALL (hz, rt, SR), exact Parseval white-noise power = b0!
            r_pole = min(max(math.exp(-math.log(1000.0) / max(SR * rt, 1.0)), 1.0e-4), 0.99999)
            w0 = 2.0 * math.pi * hz / SR
            b0 = 0.5 * (1.0 - r_pole * r_pole)
            b_res = np.array([b0, 0.0, -b0], dtype=np.float64)
            a_res = np.array([1.0, -2.0 * r_pole * math.cos(w0), r_pole * r_pole], dtype=np.float64)
            ka = 2*math.pi*hz*plan.baffle_radius_m/PrincipledLayer2.C_AIR
            directivity = 1+ka**2/(1+ka**2)
            body += (gain/norm)*math.sqrt(directivity/b0)*lfilter(b_res, a_res, exc_drive)
        slide = plan.pressure_per_sqrt_w*(math.sqrt(max(0.0, 1.0 - plan.structural_share))*tex*drive
                                         + math.sqrt(max(0.0, plan.structural_share))*sosfilt(lp, body))
        if normal_share is None:
            if plan.pressure_credit_per_w is not None:
                return self._budget_pressure(slide, plan.pressure_credit_per_w*power)
            return slide
        # A coherent rolling patch drives normal tabletop motion directly.
        accel = butter(1, min(plan.cutoff_hz, 0.45 * SR), btype="highpass", fs=SR, output="sos")
        normal_filter = np.vstack((lp, accel))
        n_norm = float(np.linalg.norm(sosfilt(normal_filter, impulse)))
        normal_tex = sosfilt(normal_filter, noise) / max(n_norm, 1.0e-15)
        normal_pressure = normal_tex*drive
        if obs.bowl_curvature_m and len(bank.frequency_hz):
            # The wall follows normal force below its first resonance too.
            # Only the portion inside the modal bandwidth drives a free ring.
            overlap = plan.cutoff_hz/np.hypot(plan.cutoff_hz, np.min(bank.frequency_hz))
            ring = traction_modes(bank, np.zeros(n), noise*drive, plan.cutoff_hz, SR)
            normal_pressure = math.sqrt(1-overlap**2)*normal_pressure + overlap*ring
        pressure = (np.sqrt(1-normal_share)*slide
                    + np.sqrt(normal_share)*plan.normal_pressure_per_sqrt_w*normal_pressure)
        return self._budget_pressure(pressure, power*(PrincipledLayer2.AIR_IMPEDANCE/(2*math.pi)))

    @staticmethod
    def _mount_pressure(velocity, obs, radius):
        if obs.support_dims_m is None and obs.specimen_dims_m is None:
            # A span-only observation specifies the legacy extended-leaf
            # approximation: refer the contact velocity to the RMS leaf speed.
            return (GLOBAL_MIC_GAIN*PrincipledLayer2.AIR_IMPEDANCE*velocity*
                    obs.support_length_m/(math.sqrt(3)*radius))
        # Compact baffled source at one metre: p = rho*A*dv/dt/(2*pi*r).
        # Limit the high-frequency impedance to the local plane-wave value.
        dims = obs.support_dims_m
        if obs.joint_submode=="hinge":
            # The moving leaf displaces the air. Project its largest face when
            # only the moving body's external envelope has been captured.
            dims = sorted(obs.specimen_dims_m,reverse=True) if obs.specimen_dims_m else dims
            span = dims[0] if dims else obs.support_length_m
            velocity = velocity*span/(math.sqrt(3)*radius)
        area = math.prod(dims[:2]) if dims else math.pi*radius**2
        tau = area/(2*math.pi*PrincipledLayer2.C_AIR)
        pole = 2*SR*tau
        pressure = lfilter([pole/(1+pole),-pole/(1+pole)],[1.,(1-pole)/(1+pole)],velocity)
        return GLOBAL_MIC_GAIN*PrincipledLayer2.AIR_IMPEDANCE*pressure

    @staticmethod
    def _captive_bank(bank, dashpot=0., stiffness=0.):
        # Distributed jaw and mating-surface losses act in parallel with the
        # body's intrinsic loss. Use a 3 ms amplitude relaxation time for the
        # loaded boundary (about 21 ms to -60 dB in the lossless-body limit).
        rate = math.log(1000.)/bank.rt60_s + 1./_CAPTIVE_RELAXATION_S
        if dashpot:
            rate += dashpot/(2*bank.mass_kg)
        frequencies = bank.frequency_hz
        if stiffness:
            frequencies = np.hypot(frequencies, np.sqrt(stiffness/bank.mass_kg)/(2*math.pi))
        return replace(bank, frequency_hz=frequencies, rt60_s=math.log(1000.)/rate,
                       loss_eta=rate/(math.pi*frequencies))

    def _render_captive_slide(self, obs, journal, wall):
        """Prescribed slip on a conforming guide excites the moving stock in bending."""
        speed = abs(obs.slip_speed_48k)
        work = obs.contact_mu*obs.load_n_48k*speed
        if len(obs.power_w_48k):
            work = np.minimum(work, obs.power_w_48k)
        radius = obs.joint_radius_m if obs.joint_radius_m is not None else obs.char_length_m/2
        if not math.isfinite(radius) or radius <= 0:
            raise ValueError("Invalid joint radius")
        stock = resolve_si_material(material_name(obs.source_body_material) or journal.name)
        dims = obs.specimen_dims_m or (obs.char_length_m, 2*radius, 2*radius)
        length, width, depth = sorted(dims, reverse=True)
        if obs.joint_submode == "screw_thread":
            # Circumferential flexure of the gripped envelope. Its effective
            # gauge follows its mass and developed area, including both ends.
            r = width/2
            gauge = min(r, obs.mass_kg/(stock.density_kg_m3*2*math.pi*r*(r+length)))
            if gauge < r/10:
                shell = BodyGeometrySpec(stock.name, "thin_bowl_shell", obs.mass_kg,
                                         (r, length, gauge), gauge)
                bank = PrincipledLayer2.compile_body_resonator(stock, shell)
            else:
                bank = PrincipledLayer2.cantilever_bank(stock, dims, length, obs.mass_kg, None)
            lead = obs.thread_pitch_m/(2*math.pi*radius)
        else:
            # The inserted blade bends about its thin axis. The bounding box
            # includes its bow; the loaded blade is at most one bore wide.
            width = min(width, 2*radius)
            gauge = min(depth, obs.mass_kg/(stock.density_kg_m3*length*width))
            bank = PrincipledLayer2.cantilever_bank(stock, (length,width,gauge),
                                                    length, obs.mass_kg, None)
            lead = 0.

        # Independent opposing summits convert a fraction of tangential work
        # into transverse motion. A thread also climbs the helix angle.
        spacing = math.sqrt(radius*journal.surface_roughness_m)
        slope = journal.surface_roughness_m/spacing
        # In addition to climbing a slope, a bristle unloads its elastic
        # shear strain on transition from static to dynamic traction.
        shear = obs.contact_mu*(1.-journal.mu_dynamic/journal.mu_static) if journal.mu_static > 0. else 0.
        if obs.joint_submode == "mortise_lock":
            # A key bit bears directly on the detents; the incident traction
            # resolves into shear and normal force at the friction angle.
            shear = obs.contact_mu
        ratio = slope*slope + lead*lead + shear*shear
        transverse = ratio/(1.+ratio)
        travel = np.cumsum(obs.slip_speed_48k)/SR
        contact_width = min(2*radius, obs.thread_pitch_m) if lead > 0. else 2*radius
        renewal = spatial_renewal(travel, spacing, max(1., contact_width/spacing),
                                  SR, speed, obs.seed)
        # Releasing the elastic fraction of the local friction work excites a
        # short modal ring even when the drive packets fall below resolution.
        z1 = journal.density_kg_m3*journal.wave_speed_m_s
        z2 = wall.density_kg_m3*wall.wave_speed_m_s
        transmission = 4*z1*z2/(z1+z2)**2
        drive = renewal*np.sqrt(transverse*transmission*work/SR)
        release_transmission = transmission
        bank = self._captive_bank(bank)
        pressure = driven_modes(drive, bank, SR)
        modes = bank.frequency_hz
        if not len(modes):
            # Sub-wavelength stock can have all resonances outside the audio band.
            # The local contact still transmits a compression wave to air.
            air = PrincipledLayer2.AIR_IMPEDANCE
            corner = min(PrincipledLayer2.C_AIR/(2*math.pi*radius), SR/5)
            pressure = band_filter(drive, (corner/2, 2*corner), SR)*math.sqrt(
                SR*air/(2*math.pi)*4*air*z1/(air+z1)**2)
        if obs.joint_submode == "screw_thread" and obs.thread_pitch_m > 0.:
            # One engaged turn of the base flexes as a narrow ring. A rounded
            # flank of pitch p has curvature scale p/(2*pi). The contact radius
            # relative to the envelope sets the fraction coupled to its shell.
            pitch = obs.thread_pitch_m
            flank_gauge = min(radius, pitch/(2*math.pi))
            collar_mass = 2*math.pi*radius*pitch*flank_gauge*journal.density_kg_m3
            collar = BodyGeometrySpec(journal.name, "thin_bowl_shell", collar_mass,
                                      (radius, pitch, flank_gauge), flank_gauge)
            rim = self._captive_bank(PrincipledLayer2.compile_body_resonator(journal, collar))
            modes = np.r_[modes, rim.frequency_hz]
            shell_share = min(1., (radius/r)**2)
            # Normal contact damping referred to the helical travel coordinate.
            impedance = journal.density_kg_m3*journal.wave_speed_m_s*pitch*flank_gauge
            flank_share = impedance/(impedance + (obs.contact_kd or 0.)*lead**2)
            # A catch impulse also unloads through this same damped flank.
            release_transmission *= flank_share
            pressure = (math.sqrt(shell_share)*pressure +
                        math.sqrt((1-shell_share)*flank_share)*driven_modes(drive, rim, SR))
        if obs.support_dims_m and obs.receiver_body_material:
            housing = resolve_si_material(obs.receiver_body_material)
            dims = obs.support_dims_m
            mass = obs.target_mass_kg or housing.density_kg_m3*math.prod(dims)
            fixture = BodyGeometrySpec(housing.name, "solid_block", mass, dims)
            mounted = self._captive_bank(PrincipledLayer2.compile_body_resonator(housing, fixture))
            if len(mounted.frequency_hz):
                # The loaded footprint covers only part of the housing face.
                # Equal and opposite contact tractions drive the two ports.
                share = min(1., math.pi*radius**2/(dims[0]*dims[1]))
                pressure = math.sqrt(1-share)*pressure - math.sqrt(share)*driven_modes(drive, mounted, SR)
                modes = np.r_[modes, mounted.frequency_hz]
        # The mated strip also launches short bending waves over its contact
        # width. Partition work between this local face and global modes.
        footprint = min(1., 2*radius/width)
        local_share = footprint**2/(1+footprint**2)
        low = min(PrincipledLayer2.C_AIR/(2*math.pi*length), SR/8)
        high = min(PrincipledLayer2.C_AIR/(2*math.pi*radius), SR/3)
        high = max(2*low, high)
        efficiency = panel_radiation(stock, (length, width, gauge), obs.mass_kg, math.sqrt(low*high))
        # A detent releases stored normal strain directly across the contact
        # footprint. Unresolved phases on the radiating face give a diffuse
        # impulse response with the same loaded decay as the resolved modes.
        t = np.arange(math.ceil(SR*_CAPTIVE_RELAXATION_S*math.log(1000.)))/SR
        # Energy travels from the patch to the face before radiating. Two
        # successive reservoirs with the same energy decay rate give a face
        # energy envelope proportional to t*exp(-2*t/tau).
        envelope = np.sqrt(t/_CAPTIVE_RELAXATION_S)*np.exp(-t/_CAPTIVE_RELAXATION_S)
        # The same face has the same impulse response across different drives.
        face_seed = zlib.crc32(repr((stock.name, length, width, gauge, radius)).encode())
        diffuse = np.random.default_rng(face_seed).standard_normal(len(t))*envelope
        pulse = band_filter(diffuse, (low, high), SR)
        pulse /= np.linalg.norm(pulse)
        texture = lfilter(pulse, [1.], drive)
        # The first unloading summit gives a compact wavefront. Bound its
        # energy by Hertz work (2/5 k delta^(5/2)) for a rounded summit of
        # radius and height h. Additional released strain spans the guide.
        summit_work = (8./15 * PrincipledLayer2.reduced_modulus(journal, wall)
                       * journal.surface_roughness_m**3)
        impulse = np.zeros_like(t)
        impulse[0] = 1.
        front = band_filter(impulse, (low, high), SR)
        loaded_fraction = min(1., 2*radius/length)
        for event in obs.events:
            at = round(event.time_s*SR)
            if 0 <= at < len(texture) and event.energy_j > 0.:
                # One hemisphere of the local wave leaves the interface, the
                # other loads the stock along with the remaining strain.
                first = .5*min(summit_work, event.energy_j)
                spread = (event.energy_j-first)*loaded_fraction
                size = min(len(pulse), len(texture)-at)
                texture[at:at+size] += (math.sqrt(first*release_transmission)*front[:size]
                                        + math.sqrt(spread*release_transmission)*pulse[:size])
        y = GLOBAL_MIC_GAIN*pressure
        y += self._render_modal_impacts(bank, obs.events, obs.n_samples, obs.mass_kg, journal, wall)
        y = math.sqrt(1-local_share)*y + GLOBAL_MIC_GAIN*texture*math.sqrt(
            local_share*efficiency*SR*PrincipledLayer2.AIR_IMPEDANCE/(2*math.pi))
        credit = self._contact_credit(replace(obs, power_w_48k=work))
        y = self._budget_pressure(y, GLOBAL_MIC_GAIN**2*credit)
        return (.84*np.tanh(y/.84)).astype(np.float32), {"mechanism":"joint_"+obs.joint_submode,
                "events_count":len(obs.events), "modes_hz":modes.tolist()}
