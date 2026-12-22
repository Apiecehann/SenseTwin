"""Fluid rendering: ports, callouts and discrete events."""
from __future__ import annotations
import math
import numpy as np
from ...core.constants import AIR_IMPEDANCE, SR
from ...core.observation import CausalSceneObservation
from ..kernels.modes import (
    band_filter, current_listener, project_source,
)
from ...core.filters import butter, sosfilt
from ..kernels.fluid import liquid_entry
from ...physics.modal.plate import plate_work_fraction
from dataclasses import replace
from ...material.si.catalog import resolve_si_material

from .basin import FluidBasinMixin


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


def _droplet_arrays(droplet_events, n: int) -> tuple:
    """Time-sorted droplet channels as owning arrays, null when none."""
    if not np.isfinite(droplet_events).all():
        raise ValueError("Non-finite droplet")
    valid = [row for row in droplet_events if 0 <= row[0] < n / SR]
    if not valid:
        return None, None, None, 0
    # Stable-sort by event time so earlier unsorted entries never block or
    # delay a later drop.
    valid.sort(key=lambda d: d[0])
    arrays = tuple(np.ascontiguousarray(
        [d[i] for d in valid], dtype=np.float64) for i in range(3))
    return *arrays, len(valid)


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
        times, radii, amplitudes, n_drops = _droplet_arrays(
            droplet_events, n)
        drops = times, radii, amplitudes
        fields = dict(
            power_w=pw, aux_power_w=apw, flow_mod=mod, bubble_rate_hz=brate,
            fill_fraction=ffrac, min_radius_m=min_r, max_radius_m=max_r,
            exp_radius=exp_r, rise_factor=rise_f, viscosity_cst=visc_cst,
            shear_gain=shear_g, bubble_gain=bub_g, cup_height_m=cup_h_m,
            cup_radius_m=cup_r_m, cup_q=cup_q, cup_mix=cup_mix,
            drop_times_s=drops[0], drop_radii_m=drops[1], drop_amps=drops[2],
            n_drops=n_drops, seed=seed)
        from ..sdt_batch import fluid

        return fluid(self, fields, out, drops)

    @staticmethod
    def _porous_breath(pressure, band, seed):
        """Diffuse vent packet powered by the supplied pressure."""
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
        hz = np.interp(np.arange(len(pressure)), ticks, rates)
        omega = (2*math.pi/SR)*hz
        release = np.sqrt(-np.expm1(-2*math.pi*width/SR))
        coupling = release*np.cos(phase+np.cumsum(omega))
        # Radiate through one real pressure port. Unradiated energy carries
        # forward, so each random phase preserves the supplied work.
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
        impulses = _entry_drive(obs, events)
        tension = liquid.surface_tension_n_m
        radius = math.sqrt(tension/(liquid.density_kg_m3*9.81))
        return liquid_entry(
            impulses, radius, liquid.density_kg_m3, obs.viscosity_cst, SR)

    @staticmethod
    def _fluid_wall_coupling(obs):
        if not obs.contact_kd or not obs.support_dims_m:
            return 1.
        name = obs.receiver_body_material or obs.secondary_material
        wall = resolve_si_material(name)
        return plate_work_fraction(
            wall, obs.vessel_floor_thickness_m, obs.contact_kd)

    def _mix_fluid_discrete_events(
            self, obs: CausalSceneObservation, out: np.ndarray,
            *, spatial: bool | None = None) -> np.ndarray | None:
        """Add vessel contacts and return spatial water sources."""
        if spatial is None:
            spatial = current_listener() is not None
        slaps = [e for e in obs.events if e.event_role == "water_slap"]
        _solids(self, obs, out)
        water = _water(self, obs, slaps)
        if spatial:
            return water
        out += water
        return None


def _entry_drive(obs, events):
    imp_j = np.zeros(obs.n_samples)
    for event in events:
        at = math.ceil(event.time_s * SR)
        if 0 <= at < obs.n_samples:
            imp_j[at] += event.energy_j
    return np.sqrt(SR * imp_j)


def _transmission(name, liquid):
    tool = resolve_si_material(name)
    modulus = tool.bulk_modulus_pa
    nu = tool.poisson
    if tool.category != "liquid" and nu < .499:
        modulus = tool.youngs_pa * (1-nu) / ((1+nu) * (1-2*nu))
    z_tool = math.sqrt(tool.density_kg_m3 * modulus)
    z_water = math.sqrt(liquid.density_kg_m3 * liquid.bulk_modulus_pa)
    return 4 * z_tool * z_water / (z_tool + z_water)**2


def _water(mix, obs, events):
    if not events:
        return np.zeros(obs.n_samples)
    liquid = resolve_si_material(obs.primary_material)
    fraction = _wet_fraction(obs, liquid)
    wet = [replace(e, energy_j=e.energy_j*fraction) for e in events]
    return _splash(mix, obs, wet, liquid)


def _wet_fraction(obs, liquid):
    fraction = .08 if obs.fluid_submode == "stir" else 1.
    if obs.source_body_material:
        fraction *= _transmission(obs.source_body_material, liquid)
    return fraction


def _project(pressure, obs, event):
    origin = event if event.position_m is not None else None
    return project_source(pressure, obs, "liquid", "basin", event=origin)


def _splash(mix, obs, events, liquid):
    fraction = .024 * (obs.fluid_submode == "surface_slap")
    entry = [replace(e, energy_j=e.energy_j*(1-fraction)) for e in events]
    water = _project(mix._water_entry(obs, entry, liquid), obs, events[0])
    if fraction:
        rng = np.random.default_rng(obs.seed)
        for event in events:
            water += _blade_front(obs, event, rng, fraction)
    return water


def _blade_front(obs, event, rng, fraction):
    at = math.ceil(event.time_s*SR)
    length = round(.028*SR)
    pulse = band_filter(rng.standard_normal(length), (800., 4500.), SR)
    pulse *= np.exp(-4*np.arange(length)/length)
    gain = math.sqrt(event.energy_j*SR*AIR_IMPEDANCE*fraction/(4*math.pi))
    end = min(obs.n_samples, at+length)
    front = np.zeros(obs.n_samples)
    if 0 <= at < end:
        front[at:end] = gain*pulse[:end-at]/np.linalg.norm(pulse)
    return _project(front, obs, event)


def _wall(mix, obs, events):
    wall = mix._container_contact(obs, events, "wall")
    if obs.fluid_submode == "wall_stir":
        wall = .14*sosfilt(butter(2, 580., fs=SR, output="sos"), wall)
    return wall


def _solids(mix, obs, out):
    sides = ("wall_graze", "basin_hit")
    wet = sides + ("submerged_floor", "water_slap")
    wall = [e for e in obs.events if e.event_role in sides]
    bottom = [e for e in obs.events if e.event_role == "submerged_floor"]
    table = [e for e in obs.events if e.event_role not in wet]
    if bottom:
        impact = mix._container_contact(obs, bottom, "wall")
        out += .48*sosfilt(butter(2, 1200., fs=SR, output="sos"), impact)
    _other_hits(mix, obs, out, wall, table)


def _other_hits(mix, obs, out, wall, table):
    if wall:
        out += _wall(mix, obs, wall)
    if table:
        out += mix._container_contact(obs, table, "table")
