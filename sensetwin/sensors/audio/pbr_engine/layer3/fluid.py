"""Fluid mechanisms for the acoustic renderer."""
from __future__ import annotations

from .common import *  # noqa: F401,F403
from .common import _CAPTIVE_RELAXATION_S  # noqa: F401


class FluidMixin:
    def _call_fluid_c(
        self,
        power_w: np.ndarray,
        aux_power_w: np.ndarray,
        flow_mod: np.ndarray,
        bubble_rate_hz: np.ndarray,
        fill_fraction: np.ndarray,
        min_r: float,
        max_r: float,
        exp_r: float,
        rise_f: float,
        visc_cst: float,
        shear_g: float,
        bub_g: float,
        cup_h_m: float,
        cup_r_m: float,
        cup_q: float,
        cup_mix: float,
        droplet_events: list[tuple[float, float, float]],
        seed: int,
        n_samples: int | None = None,
    ) -> np.ndarray:
        n = int(n_samples) if n_samples is not None else len(power_w)
        if n <= 0:
            return np.zeros(0, dtype=np.float64)

        def _req_buf(arr: np.ndarray, name: str) -> np.ndarray:
            a = np.asarray(arr, dtype=np.float64)
            if a.ndim != 1:
                raise ValueError(f"Fluid buffer {name!r} must be 1D, got shape {a.shape}")
            if len(a) == 0:
                return np.zeros(n, dtype=np.float64)
            if len(a) != n:
                raise ValueError(f"Fluid buffer {name!r} length {len(a)} does not match n_samples={n}")
            if not np.all(np.isfinite(a)):
                raise ValueError(f"Fluid buffer {name!r} contains non-finite values")
            return np.ascontiguousarray(a, dtype=np.float64)

        pw = _req_buf(power_w, "power_w")
        apw = _req_buf(aux_power_w, "aux_power_w")
        mod = _req_buf(flow_mod, "flow_mod")
        brate = _req_buf(bubble_rate_hz, "bubble_rate_hz")
        ffrac = _req_buf(fill_fraction, "fill_fraction")
        out = np.zeros(n, dtype=np.float64)

        # Stable-sort droplet tuples by event time so earlier unsorted entries never block/delay later drops.
        valid_drops = [
            (float(d[0]), float(d[1]), float(d[2]))
            for d in droplet_events
            if math.isfinite(d[0]) and math.isfinite(d[1]) and math.isfinite(d[2]) and 0.0 <= float(d[0]) < n / float(SR)
        ]
        valid_drops.sort(key=lambda d: d[0])
        n_drops = len(valid_drops)
        if n_drops > 0:
            d_t = np.ascontiguousarray([d[0] for d in valid_drops], dtype=np.float64)
            d_r = np.ascontiguousarray([d[1] for d in valid_drops], dtype=np.float64)
            d_a = np.ascontiguousarray([d[2] for d in valid_drops], dtype=np.float64)
            p_dt = d_t.ctypes.data_as(C.POINTER(C.c_double))
            p_dr = d_r.ctypes.data_as(C.POINTER(C.c_double))
            p_da = d_a.ctypes.data_as(C.POINTER(C.c_double))
        else:
            p_dt = C.POINTER(C.c_double)()
            p_dr = C.POINTER(C.c_double)()
            p_da = C.POINTER(C.c_double)()

        rc = self.sdt_so.sdt_pbr_render_fluid_stir(
            pw.ctypes.data_as(C.POINTER(C.c_double)),
            apw.ctypes.data_as(C.POINTER(C.c_double)),
            mod.ctypes.data_as(C.POINTER(C.c_double)),
            brate.ctypes.data_as(C.POINTER(C.c_double)),
            ffrac.ctypes.data_as(C.POINTER(C.c_double)),
            C.c_double(min_r),
            C.c_double(max_r),
            C.c_double(exp_r),
            C.c_double(rise_f),
            C.c_double(visc_cst),
            C.c_double(shear_g),
            C.c_double(bub_g),
            C.c_double(cup_h_m),
            C.c_double(cup_r_m),
            C.c_double(cup_q),
            C.c_double(cup_mix),
            p_dt,
            p_dr,
            p_da,
            C.c_int(n_drops),
            C.c_uint64(seed),
            C.c_double(float(SR)),
            out.ctypes.data_as(C.POINTER(C.c_double)),
            C.c_int(n),
        )
        if rc != 0:
            raise RuntimeError(f"sdt_pbr_render_fluid_stir failed with code {rc}")
        return out

    @staticmethod
    def _porous_breath(pressure, band, seed):
        """One diffuse vent packet. Each pressure sample feeds acoustic energy, not phase."""
        lo, hi = band
        if not 0 < lo < min(hi, .48*SR):
            return np.zeros_like(pressure)
        hi = min(hi, .48*SR)
        width = hi-lo
        rng = np.random.default_rng(seed)
        phase = rng.uniform(0., 2*math.pi)
        # The central half of the vent band is frequency spread between flow
        # paths. The other half is the local packet's half-power bandwidth.
        tick = max(1, round(SR/width))
        ticks = np.arange(0, len(pressure)+tick, tick)
        rates = rng.uniform(lo+width/4, hi-width/4, len(ticks))
        omega = (2*math.pi/SR)*np.interp(np.arange(len(pressure)), ticks, rates)
        coupling = np.sqrt(-np.expm1(-2*math.pi*width/SR))*np.cos(phase+np.cumsum(omega))
        # Radiate through one real pressure port. Unradiated energy carries
        # forward, so short gated bursts retain their work at every random phase.
        out = np.empty_like(pressure)
        energy = 0.
        for i, p in enumerate(pressure):
            energy += p*p
            out[i] = coupling[i]*math.sqrt(energy)
            energy -= out[i]*out[i]
        return out

    @staticmethod
    def _water_entry(obs, events, liquid):
        if not events:
            return np.zeros(obs.n_samples)
        if not liquid.surface_tension_n_m:
            liquid = resolve_si_material("water")
        imp_j = np.zeros(obs.n_samples, dtype=np.float64)
        clip_end = min(obs.duration_s, obs.n_samples / float(SR))
        for event in events:
            if not (0.0 <= event.time_s < clip_end) or event.energy_j <= 0.0:
                continue
            at = min(obs.n_samples - 1, int(round(event.time_s * SR)))
            imp_j[at] += float(event.energy_j)
        impulses = np.sqrt(SR * imp_j)
        radius = math.sqrt(liquid.surface_tension_n_m/(liquid.density_kg_m3*9.81))
        return GLOBAL_MIC_GAIN*liquid_entry(impulses,radius,liquid.density_kg_m3,obs.viscosity_cst,SR)

    @staticmethod
    def _fluid_wall_coupling(obs):
        if not obs.contact_kd or not obs.support_dims_m:
            return 1.
        wall = resolve_si_material(obs.receiver_body_material or obs.secondary_material)
        return PrincipledLayer2.plate_work_fraction(wall,obs.vessel_floor_thickness_m,obs.contact_kd)

    def _mix_fluid_discrete_events(self, obs: CausalSceneObservation, out: np.ndarray) -> None:
        """Mix discrete water slaps, vessel wall/basin hits, and table set-downs onto a fluid buffer."""
        if not obs.events:
            return
        slap_evs = [e for e in obs.events if e.event_role == "water_slap"]
        wall_evs = [e for e in obs.events if e.event_role in ("wall_graze", "basin_hit")]
        bottom = [e for e in obs.events if e.event_role == "submerged_floor"]
        set_evs = [e for e in obs.events if e.event_role not in ("water_slap", "wall_graze", "basin_hit", "submerged_floor")]
        if slap_evs:
            liquid = resolve_si_material(obs.primary_material)
            if obs.source_body_material:
                tool = resolve_si_material(obs.source_body_material)
                if tool.category != "liquid" and tool.poisson < 0.499:
                    longitudinal = tool.youngs_pa * (1.0 - tool.poisson) / ((1.0 + tool.poisson) * (1.0 - 2.0 * tool.poisson))
                else:
                    longitudinal = tool.bulk_modulus_pa
                z_tool = math.sqrt(tool.density_kg_m3 * longitudinal)
                z_liquid = math.sqrt(liquid.density_kg_m3 * liquid.bulk_modulus_pa)
                transmission = 4.0 * z_tool * z_liquid / ((z_tool + z_liquid) ** 2)
                slap_evs = [replace(e, energy_j=e.energy_j * transmission) for e in slap_evs]
            if obs.fluid_submode == "stir":
                # Small wetted spoon tip entrains only a capillary pocket.
                slap_evs = [replace(e, energy_j=.08*e.energy_j) for e in slap_evs]
            out += self._water_entry(obs, slap_evs, liquid)
            if obs.fluid_submode == "surface_slap":
                # Rapid displacement across the blade produces a short
                # broadband pulse, with duration set by the wet contact span.
                rng = np.random.default_rng(obs.seed)
                for e in slap_evs:
                    at = round(e.time_s*SR)
                    length = max(1, round(.028*SR))
                    pulse = band_filter(rng.standard_normal(length), (800., 4500.), SR)
                    pulse *= np.exp(-4*np.arange(length)/length)
                    gain = math.sqrt(e.energy_j*SR*PrincipledLayer2.AIR_IMPEDANCE*.024/(4*math.pi))
                    end = min(len(out), at+length)
                    if 0 <= at < end:
                        out[at:end] += GLOBAL_MIC_GAIN*gain*pulse[:end-at]/max(np.linalg.norm(pulse), 1e-15)
        if bottom:
            impact = self._container_contact(obs, bottom, "wall")
            # Water loading damps the ringing basin and transmits primarily
            # the first low-frequency flexural pulse through its wall.
            out += .48*sosfilt(butter(2, 1200., fs=SR, output="sos"), impact)
        if wall_evs:
            wall = self._container_contact(obs, wall_evs, "wall")
            if obs.fluid_submode == "wall_stir":
                wall = .14*sosfilt(butter(2, 580., fs=SR, output="sos"), wall)
            out += wall
        if set_evs:
            out += self._container_contact(obs, set_evs, "table")

    def _render_fluid_basin_stir(self, obs: CausalSceneObservation) -> tuple[np.ndarray, dict[str, Any]]:
        n = obs.n_samples
        visc = max(obs.viscosity_cst, .05)
        sub = obs.fluid_submode
        liquid = resolve_si_material(obs.primary_material)
        if not liquid.surface_tension_n_m:
            liquid = resolve_si_material("clear_water")
        rho, sigma = liquid.density_kg_m3, liquid.surface_tension_n_m
        capillary = math.sqrt(sigma/(rho*9.81))
        # Relative Ohnesorge number at the capillary length. Viscous and
        # interfacial losses preferentially extinguish the smallest cavities.
        oh_rel = visc*math.sqrt((rho/998.)*(.0728/sigma)*(.002727/capillary))
        size = capillary*np.clip(oh_rel**.60, .45, 3.8)
        head = rho*9.81*(obs.jet_fall_m or 0.)
        size *= (101325/(101325+head))**(1/4.2)
        lo, hi = .27*size, 1.38*size
        exponent = 1 + 1.2/(1+oh_rel*.5)
        rise = .30/(1+.55*oh_rel)
        mobility = 1/(1+oh_rel)
        jet = sub in {"pour", "fill", "shake_pour"}
        gentle = sub in {"slosh", "stir", "wall_stir", "surface_slap", "liquid_impact", "object_drop"}
        zero = np.zeros(n)
        power = obs.power_w_48k if len(obs.power_w_48k) else zero
        aux = obs.aux_power_w_48k if len(obs.aux_power_w_48k) else zero
        drops = list(obs.droplet_events)
        film_count = 0
        if sub == "viscous_lift":
            pressure, film_count = film_drain(obs, SR)
            out = GLOBAL_MIC_GAIN*pressure
        else:
            out = zero.copy()

        if sub != "viscous_lift" or drops:
            rate = np.clip(obs.bubble_rate_48k, 0., 420.)
            if len(rate):
                for event in obs.events:
                    at = max(0, round(event.time_s*SR))
                    rate[at:at+round(.045*SR)] = 0.
                rate *= 1. if jet else .035
                # Supply both populations as individual SDT bubbles so that
                # their radii, birth rate and energy follow this interface.
                drops += entrained_bubbles(rate, power, lo, hi, exponent, .19,
                                           obs.seed ^ 0x29, SR, rho, visc)
                if jet:
                    drops += entrained_bubbles(rate*(2*mobility)**2, power, .46*lo, .44*hi,
                                               exponent, .10*(2*mobility)**2, obs.seed ^ 0x39, SR, rho, visc)

            wall = math.sqrt(self._fluid_wall_coupling(obs))
            mix = obs.vessel_cup_mix
            if sub == "slosh":
                f0 = obs.fill_fraction_48k[0] if len(obs.fill_fraction_48k) else .5
                depth = obs.vessel_height_m*(f0 or .5)
                mix = 2*depth/(2*depth+obs.vessel_radius_m)
            native = self._call_fluid_c(
                power_w=power if jet else zero, aux_power_w=zero,
                flow_mod=obs.flow_mod_48k, bubble_rate_hz=zero, fill_fraction=obs.fill_fraction_48k,
                min_r=lo, max_r=hi, exp_r=exponent, rise_f=rise, visc_cst=visc,
                shear_g=self.shear_source*.52 if jet else 0., bub_g=self.bubble_source,
                cup_h_m=obs.vessel_height_m, cup_r_m=obs.vessel_radius_m,
                cup_q=(5.4 if jet else 3.2)*wall, cup_mix=mix*wall,
                droplet_events=drops, seed=obs.seed, n_samples=n)
            transfer = math.sqrt(PrincipledLayer2.AIR_IMPEDANCE/(4*math.pi))
            cutoff = min(.43*SR, 7300*(2*mobility)**1.65)
            out += GLOBAL_MIC_GAIN*transfer*sosfilt(butter(2, max(220., cutoff), fs=SR, output="sos"), native)
            noise = np.random.default_rng(obs.seed ^ 0x4F).uniform(-math.sqrt(3), math.sqrt(3), n)
            z = math.sqrt(rho*liquid.bulk_modulus_pa)
            transmission = 4*z*PrincipledLayer2.AIR_IMPEDANCE/(z+PrincipledLayer2.AIR_IMPEDANCE)**2
            scale = GLOBAL_MIC_GAIN*transfer*math.sqrt(transmission)
            milky_jet = jet and liquid.name == "milk_liquid"
            if milky_jet:
                # Keep open-jet cavities independent of the low-passed spray.
                glugs = surface_bubbles(power, rate, capillary*1.25, rho, visc, obs.seed+7, SR) if len(rate) else zero
                out += 2.6*scale*glugs
            if jet:
                spray = band_filter(noise, (.16*cutoff, cutoff), SR)
                out += scale*np.sqrt(power)*spray*(2*mobility)**2
            if sub == "fill" and len(obs.fill_fraction_48k):
                resonant = air_column_noise(noise*np.sqrt(power), obs.fill_fraction_48k,
                                           obs.vessel_height_m, obs.vessel_radius_m, 10., SR)
                out += 2.5*scale*resonant
            bed = power if gentle else aux
            if np.any(bed):
                upper = (850. if sub == "stir" else 650.)*math.sqrt(2*mobility)
                lap = band_filter(noise, (120., max(230., upper)), SR)
                lubricated = sub in {"stir", "wall_stir"} and obs.source_body_material == "silicone"
                coupling = math.sqrt(1-mix + mix*wall**2) if sub == "slosh" else 1.
                if sub == "object_drop":
                    # The submerged wake couples to the lowest basin surface
                    # mode with evanescent amplitude exp(-k*z) at body depth.
                    depth = .5*min(obs.specimen_dims_m or (.043,))
                    coupling *= math.exp(-math.pi*depth/obs.vessel_radius_m)
                if lubricated or sub == "wall_stir":
                    coupling *= .45
                if sub in {"stir", "wall_stir", "surface_slap"} or (milky_jet and sub == "shake_pour"):
                    enclosed = sub == "shake_pour"
                    creamy = lubricated or sub == "wall_stir" or enclosed
                    radius = capillary*(1.5 if creamy else .76)*max(1., (visc/3)**.28)
                    coupling /= max(1., (visc/3)**.25)
                    f = math.sqrt(3*1.4*101325/rho)/(2*math.pi*radius)
                    ripple = band_filter(noise, (.55*f, 1.7*f), SR)
                    rate_hz = np.minimum(45., (65. if enclosed else 100.)*np.sqrt(bed)*math.sqrt(mobility))
                    pops = surface_bubbles(bed, rate_hz, radius, rho, visc, obs.seed+5, SR)
                    lap = .55*lap+.55*ripple
                    out += .70*scale*pops*coupling
                    if sub == "surface_slap":
                        lap += .7*ripple
                out += scale*np.sqrt(bed)*lap*coupling
        self._mix_fluid_discrete_events(obs, out)
        return (.89*np.tanh(out/.89)).astype(np.float32), {
            "mechanism": "fluid_slap" if sub == "surface_slap" else "fluid_"+sub,
            "viscosity_cst": visc, "droplets_count": len(obs.droplet_events)+film_count,
            "events_count": len(obs.events),
        }
