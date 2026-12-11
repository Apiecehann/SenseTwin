"""Fluid rendering: ports, callouts and discrete events."""
from __future__ import annotations
import ctypes as C
import math
import numpy as np
from ...core.constants import AIR_IMPEDANCE, SR
from ...core.observation import CausalSceneObservation
from ..constants import GLOBAL_MIC_GAIN
from ..kernels.modes import (
    band_filter, current_listener, project_gained_source, project_source,
    statistical_power_sum,
)
from scipy.signal import butter
from ..kernels.fluid import liquid_entry
from ...physics.modal.plate import plate_work_fraction
from dataclasses import replace
from ...material.si.catalog import resolve_si_material
from scipy.signal import sosfilt

from .basin import FluidBasinMixin
from ..native_buffer import float64_buffer_address


def _fluid_shape(arr, name: str) -> np.ndarray:
    """1-D float64 view of a per-sample native input."""
    a = np.asarray(arr, dtype=np.float64)
    if a.ndim != 1:
        raise ValueError(
            f"Fluid buffer {name!r} must be 1D, got shape {a.shape}")
    return a


def _fluid_check_length(a: np.ndarray, name: str, n: int) -> None:
    """Reject a non-empty channel that cannot describe the requested span."""
    if len(a) != n:
        raise ValueError(
            f"Fluid buffer {name!r} length {len(a)} does not match "
            f"n_samples={n}")
    if not np.all(np.isfinite(a)):
        raise ValueError(f"Fluid buffer {name!r} contains non-finite values")


def _fluid_buffer(arr, name: str, n: int) -> np.ndarray:
    """Native buffer, zero-filled when the source channel is empty."""
    a = _fluid_shape(arr, name)
    if len(a) == 0:
        return np.zeros(n, dtype=np.float64)
    _fluid_check_length(a, name, n)
    return np.ascontiguousarray(a, dtype=np.float64)


def _fluid_buffers(power_w, aux_power_w, flow_mod, bubble_rate_hz,
                   fill_fraction, n: int) -> tuple:
    """The five per-sample native input buffers in ABI order."""
    sources = ((power_w, "power_w"), (aux_power_w, "aux_power_w"),
               (flow_mod, "flow_mod"), (bubble_rate_hz, "bubble_rate_hz"),
               (fill_fraction, "fill_fraction"))
    return tuple(_fluid_buffer(arr, name, n) for arr, name in sources)


def _droplet_pointers(droplet_events, n: int) -> tuple:
    """Time-sorted droplet tuples as ctypes pointers (null when none)."""
    valid = [
        (float(d[0]), float(d[1]), float(d[2]))
        for d in droplet_events
        if math.isfinite(d[0]) and math.isfinite(d[1])
        and math.isfinite(d[2]) and 0.0 <= float(d[0]) < n/float(SR)
    ]
    if not valid:
        null = C.POINTER(C.c_double)()
        return null, null, null, 0
    # Stable-sort by event time so earlier unsorted entries never block or
    # delay a later drop.
    valid.sort(key=lambda d: d[0])
    arrays = [np.ascontiguousarray([d[i] for d in valid], dtype=np.float64)
              for i in range(3)]
    times, radii, amplitudes = (float64_buffer_address(a) for a in arrays)
    return times, radii, amplitudes, len(valid)


class FluidMixin(FluidBasinMixin):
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

        pw, apw, mod, brate, ffrac = _fluid_buffers(
            power_w, aux_power_w, flow_mod, bubble_rate_hz, fill_fraction, n)
        out = np.zeros(n, dtype=np.float64)
        d_t, d_r, d_a, n_drops = _droplet_pointers(droplet_events, n)
        voice = getattr(self.sdt_so, "sdt_pbr_render_fluid_stir", None)
        if voice is None:
            raise RuntimeError("The fluid_stir voice requires the native SDT bridge")
        rc = voice(
            float64_buffer_address(pw),
            float64_buffer_address(apw),
            float64_buffer_address(mod),
            float64_buffer_address(brate),
            float64_buffer_address(ffrac),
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
            d_t,
            d_r,
            d_a,
            C.c_int(n_drops),
            C.c_uint64(seed),
            C.c_double(float(SR)),
            float64_buffer_address(out),
            C.c_int(n),
        )
        if rc != 0:
            raise RuntimeError(
                f"sdt_pbr_render_fluid_stir failed with code {rc}")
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
        return plate_work_fraction(wall,obs.vessel_floor_thickness_m,obs.contact_kd)

    def _mix_fluid_discrete_events(
            self, obs: CausalSceneObservation, out: np.ndarray,
            *, spatial: bool | None = None) -> np.ndarray | None:
        """Mix discrete water slaps, vessel wall/basin hits, and table set-downs onto a fluid buffer."""
        if spatial is None:
            spatial = current_listener() is not None
        discrete = np.zeros_like(out) if spatial else None
        if not obs.events:
            return discrete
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
            water = self._water_entry(obs, slap_evs, liquid)
            if spatial:
                water = project_gained_source(
                    water, obs, "liquid", "basin",
                    event=slap_evs[0]
                    if slap_evs[0].position_m is not None else None)
            if spatial:
                discrete += water
            else:
                out += water
            if obs.fluid_submode == "surface_slap":
                # Rapid displacement across the blade produces a short
                # broadband pulse, with duration set by the wet contact span.
                rng = np.random.default_rng(obs.seed)
                for event in slap_evs:
                    at = round(event.time_s*SR)
                    length = max(1, round(.028*SR))
                    pulse = band_filter(rng.standard_normal(length), (800., 4500.), SR)
                    pulse *= np.exp(-4*np.arange(length)/length)
                    gain = math.sqrt(
                        event.energy_j*SR*AIR_IMPEDANCE*.024/(4*math.pi))
                    end = min(len(out), at+length)
                    if 0 <= at < end:
                        front = gain*pulse[:end-at]/max(
                            np.linalg.norm(pulse), 1e-15)
                        if spatial:
                            front = project_source(
                                front, obs, "liquid", "basin",
                                event=event
                                if event.position_m is not None else None)
                        if spatial:
                            discrete[at:end] += GLOBAL_MIC_GAIN*front
                        else:
                            out[at:end] += GLOBAL_MIC_GAIN*front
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
        return discrete
