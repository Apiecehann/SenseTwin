"""Joint modulation, pluck pressure and fixture banks."""
from __future__ import annotations
import ctypes as C
import math
import numpy as np
from ...core.constants import AIR_IMPEDANCE, C_AIR, SR
from ...physics.bodies import BodyGeometrySpec
from ..constants import GLOBAL_MIC_GAIN, _CAPTIVE_RELAXATION_S
from ...physics.body import compile_body_resonator
from ...physics.radiation import PlateAperture
from ...physics.slide.fields import aperture_radiation
from ...core.contact_law import reduced_modulus
from dataclasses import replace
from ...material.si.catalog import resolve_si_material
from ..native_buffer import float64_buffer_address
from ..kernels.modes import listener_gain_track, project_source


def _piston(points, m, n):
    """A rigid face: every point moves together."""
    return np.ones(len(points))


def _surface_phase(dims, frequencies):
    """Aperture phase of a face whose level is calibrated as a power.

    The mount path is calibrated by the radiated share of the root power, not
    by the aperture magnitude, so the aperture contributes its retarded phase
    only. That phase is what lets the mount and the panel add as pressures.
    """
    phases = []
    for frequency in frequencies:
        aperture = PlateAperture(dims, [(1, 1, float(frequency), 1.0)],
                                 _piston)
        gain = complex(aperture.gain_at(float(frequency))[0])
        phases.append(gain/abs(gain) if abs(gain) > 0.0 else 0.0j)
    return np.array(phases, dtype=complex)


def _face_bank(material, dims, mass):
    """A panel bank for a face whose radiated share the mount needs."""
    geom = BodyGeometrySpec(
        material.name, "flat_table", float(mass), tuple(dims), dims[2], "free")
    return compile_body_resonator(material, geom)


def _retarget_mount(obs, bank, magnitude):
    """Retarget a resolved mount path from its bank's declared geometry."""
    from ..listener import current_listener
    if current_listener() is None:
        return magnitude
    gain = bank.radiation_gain
    track = listener_gain_track(bank, obs.n_samples)
    ratio = np.divide(track, gain[:, None], out=np.zeros_like(track),
                      where=np.abs(gain[:, None]) > 0.0)
    return magnitude[:, None]*ratio


def _pluck_mount(obs, bank, material, length, width, gauge):
    """Complex mount pressure and its loss, for the bench and the base."""
    omega = 2*math.pi*bank.frequency_hz
    bench = resolve_si_material(obs.table_material or "hardwood")
    a, b, h = obs.table_dims_m or (
        obs.support_length_m, obs.support_length_m, width)
    flex = h*bench.wave_speed_m_s/math.sqrt(12*(1-bench.poisson**2))
    impedance = 8*bench.density_kg_m3*h*flex
    beta = length*np.sqrt(omega/(gauge*material.wave_speed_m_s/math.sqrt(12)))
    root_ratio = (4*(np.sinh(beta)-np.sin(beta))
                  /(beta*(np.cosh(beta)+np.cos(beta))))
    force_per_speed = bank.mass_kg*omega*root_ratio
    root_loss = force_per_speed**2/impedance
    bench_bank = _face_bank(
        bench, (a, b, h), bench.density_kg_m3*a*b*h)
    bench_efficiency = np.array([
        aperture_radiation(bench_bank, f) for f in bank.frequency_hz])
    magnitude = np.sqrt(AIR_IMPEDANCE*root_loss*bench_efficiency/(4*math.pi))
    mount = magnitude*_surface_phase((a, b, h), bank.frequency_hz)
    mount = _retarget_mount(obs, bench_bank, mount)
    if not obs.specimen_dims_m:
        return mount, root_loss
    u, v, _ = sorted(obs.specimen_dims_m, reverse=True)
    thickness = min(obs.specimen_dims_m[2],
                    obs.mass_kg/(material.density_kg_m3*u*v))
    flex_base = thickness*material.wave_speed_m_s/math.sqrt(
        12*(1-material.poisson**2))
    base_f = math.pi*flex_base*(u**-2+v**-2)/2
    base_z = 8*material.density_kg_m3*thickness*flex_base
    base_loss = force_per_speed**2/(base_z*(1+(base_f/bank.frequency_hz)**2))
    base_bank = _face_bank(material, (u, v, thickness), obs.mass_kg)
    base_efficiency = np.array([
        aperture_radiation(base_bank, f) for f in bank.frequency_hz])
    base = (np.sqrt(AIR_IMPEDANCE*base_loss*base_efficiency/(4*math.pi))
            *_surface_phase((u, v, thickness), bank.frequency_hz))
    base = _retarget_mount(obs, base_bank, base)
    return mount + base, root_loss + base_loss


class JointPartsMixin:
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

        voice = getattr(self.sdt_so, "sdt_pbr_render_lugre_friction", None)
        if voice is None:
            raise RuntimeError("The lugre_friction voice requires the native SDT bridge")
        rc = voice(
            float64_buffer_address(f_arr),
            float64_buffer_address(rt_arr),
            float64_buffer_address(m_arr),
            float64_buffer_address(g_arr),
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
            float64_buffer_address(vs_arr),
            float64_buffer_address(fn_arr),
            float64_buffer_address(out),
            C.c_int(n),
        )
        if rc != 0:
            raise RuntimeError(f"sdt_pbr_render_lugre_friction failed with code {rc}")
        return out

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
        ka2 = (2*math.pi*hz/C_AIR)**2*area/math.pi
        radiation = AIR_IMPEDANCE*area*ka2/(1+ka2)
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
            out[at:at+size] += (GLOBAL_MIC_GAIN*math.sqrt(power*AIR_IMPEDANCE/(2*math.pi))
                                *pulse[:size])
        return out

    @staticmethod
    def _pluck_pressure(obs, bank, material, length, width, gauge):
        """Release the static tip deflection into clamped-free bending modes and release front."""
        y = np.zeros(obs.n_samples)
        omega = 2*math.pi*bank.frequency_hz
        has_modes = len(omega) > 0
        from ..listener import current_listener
        spatial = current_listener() is not None
        if has_modes:
            compliance = 1/(bank.mass_kg*omega**2)
            share = compliance/compliance.sum()
            kw = omega*width/C_AIR
            # Both radiation paths are driven by the same modal velocity, so
            # they add as complex pressures instead of in power.
            body = bank.radiation_gain*kw/np.sqrt(1+kw**2)
            mount, root_loss = _pluck_mount(obs, bank, material, length,
                                            width, gauge)
            if spatial:
                body_gain = listener_gain_track(bank, obs.n_samples)
                body = body_gain*kw[:, None]/np.sqrt(1+kw[:, None]**2)
            pickup = body + mount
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
                if spatial:
                    pressure = pressure[:, at:]
                for w,rate,amplitude in zip(omega,decay,pressure):
                    envelope = np.exp(-rate*t)
                    y[at:] += envelope*(amplitude.real*np.sin(w*t)
                                       + amplitude.imag*np.cos(w*t))
            # Independent fingertip/root release front runs even if all bending modes exceed 20 kHz.
            flex = gauge*material.wave_speed_m_s/math.sqrt(12)
            duration = max(3.0 / SR, length*width/(math.pi*flex))
            nt = max(3, round(duration*SR))
            front = np.sin(2*math.pi*(np.arange(nt)+.5)/nt)
            n_seg = min(nt, len(y)-at)
            front = force*front[:n_seg]/(4*math.pi*C_AIR*duration)
            y[at:at+n_seg] += project_source(
                front, obs, "specimen", "support",
                event=event if event.position_m else None)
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
        bank = compile_body_resonator(material,panel,strike_points=points)
        mean_square = np.outer(weights,weights).ravel() @ (bank.per_event_pickup_gains**2)/4
        bank = replace(bank,per_event_pickup_gains=np.sqrt(mean_square)[None,:])
        load = obs.contact_kd or 0.
        if obs.mechanism_kind=="joint_lugre_and_seal":
            h = dims[2]
            impedance = 8*h*h*math.sqrt(material.density_kg_m3*material.youngs_pa/(12*(1-material.poisson**2)))
            radius = min(obs.specimen_dims_m or (obs.char_length_m,))/2
            modulus = reduced_modulus(resolve_si_material(obs.primary_material),material)
            stiffness = (6*modulus**2*radius*obs.mass_kg*9.81)**(1/3)
            load += impedance/(1+(2*math.pi*bank.frequency_hz*impedance/stiffness)**2)
        return bank.with_damping_load(load)
