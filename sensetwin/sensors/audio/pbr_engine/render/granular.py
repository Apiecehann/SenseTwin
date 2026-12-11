"""Granular mechanisms for the acoustic renderer."""
from __future__ import annotations

import math
import numpy as np
from ..core.constants import AIR_IMPEDANCE, SR
from typing import Any
from ..core.observation import CausalSceneObservation
from .constants import GLOBAL_MIC_GAIN, _CAPTIVE_RELAXATION_S
from .kernels.tracks import grain_impacts
from .kernels.phases import event_phases
from .kernels.soft import limit_deformation_work
from .kernels.modes import (
    current_listener, listener_anchor, project_source,
    statistical_power_sum,
)
from .kernels.grain_render import render_grains
from dataclasses import replace
from ..material.si.catalog import resolve_si_material


def _statistical_power_sum(tracks):
    """Combine independently owned phase-free tracks without cancellation."""
    return statistical_power_sum(tracks)


def _plunge_events(obs):
    dry = [replace(event, tau_c_s=None) for event in obs.events
           if event.event_role == "dry_chute_grain"]
    wet = [event for event in obs.events
           if event.event_role != "dry_chute_grain"]
    return dry, wet


def _plunge_geometry(obs):
    dims = obs.specimen_dims_m
    span = dims[0] if dims else 2 * obs.vessel_radius_m
    aspect = dims[1] / dims[0] if dims else 1.0
    return span, aspect


class GranularMixin:
    def _render_granular_flow(
            self, obs: CausalSceneObservation
    ) -> tuple[np.ndarray, dict[str, Any]]:
        listener_anchor(
            obs, "grain_contacts", "specimen", "support", "liquid", "vessel")
        if (obs.granular_submode == "water_plunge"
                and "grain_contacts" not in obs.scene_bodies):
            return self._render_water_plunge(obs)
        return self._render_granular_bed(obs)

    def _render_water_plunge(self, obs):
        n = obs.n_samples
        fluid = self._plunge_fluid(obs, n)
        dry, wet = _plunge_events(obs)
        grain = resolve_si_material(obs.primary_material)
        cup = resolve_si_material(obs.source_body_material or "ceramic")
        radius = obs.grain_radius_m or grain.grain_radius_m
        span, aspect = _plunge_geometry(obs)
        dry_track = grain_impacts(
            dry, n, SR, replace(grain, grain_radius_m=radius), cup, span,
            obs.vessel_floor_thickness_m, aspect, GLOBAL_MIC_GAIN,
            obs.grain_mass_kg, phase_seed=obs.seed + 12,
        )
        slap = self._water_entry(
            obs, wet, resolve_si_material(obs.secondary_material))
        slap = slap * event_phases(obs.seed + 14, 1)[0]
        # Fluid, dry grains and wet slaps are independently owned.
        if current_listener() is not None:
            fluid = project_source(fluid, obs, "liquid", "vessel", "cup")
            dry_track = project_source(
                dry_track, obs, "specimen", "grain_contacts",
                event=dry[0] if dry and dry[0].position_m else None)
            slap = project_source(
                slap, obs, "liquid", "vessel",
                event=wet[0] if wet and wet[0].position_m else None)
        pressure = np.tanh(_statistical_power_sum(
            (fluid, dry_track, slap)) / 0.95) * 0.95
        return pressure.astype(np.float32), {
            "mechanism": "granular_water_plunge",
            "dry_cup_grains": len(dry),
            "surface_slaps": len(wet),
            "entrained_bubbles": len(obs.droplet_events),
        }

    def _plunge_fluid(self, obs, n):
        power = obs.power_w_48k if len(obs.power_w_48k) else np.zeros(n)
        scale = GLOBAL_MIC_GAIN * math.sqrt(AIR_IMPEDANCE / (4 * math.pi))
        return scale * self._call_fluid_c(
            power_w=power,
            aux_power_w=np.zeros(n, dtype=np.float64),
            flow_mod=obs.flow_mod_48k,
            bubble_rate_hz=obs.bubble_rate_48k,
            fill_fraction=np.zeros(n, dtype=np.float64),
            min_r=0.0010,
            max_r=0.0038,
            exp_r=1.75,
            rise_f=0.15,
            visc_cst=max(float(obs.viscosity_cst), 0.8),
            shear_g=self.shear_source * 0.45,
            bub_g=self.bubble_source * 1.40,
            cup_h_m=obs.vessel_height_m,
            cup_r_m=obs.vessel_radius_m,
            cup_q=3.0,
            cup_mix=0.0,
            droplet_events=obs.droplet_events,
            seed=obs.seed,
            n_samples=n,
        )

    def _render_granular_bed(self, obs):
        n = obs.n_samples
        bed, grains, grain_meta = render_grains(obs, SR, GLOBAL_MIC_GAIN)
        setdown, setdown_count = self._setdown_track(obs, n)
        grain_energy = float(np.sum(grains ** 2)) / float(SR)
        bed_energy = float(np.sum(bed ** 2)) / float(SR)
        # The bed, impact stream and container process have no shared phase.
        if current_listener() is not None:
            bed = project_source(bed, obs, "grain_contacts", "support")
            grains = project_source(
                grains, obs, "grain_contacts", "support",
                event=next((ev for ev in obs.events
                            if ev.event_role == "grain"
                            and ev.position_m is not None), None))
        pressure = np.tanh(_statistical_power_sum(
            (bed, grains, setdown)) / 0.95) * 0.95
        pressure = self._limit_granular_pressure(pressure, obs)
        return pressure.astype(np.float32), {
            "mechanism": f"granular_{obs.granular_submode}",
            **grain_meta,
            "setdown_impacts": setdown_count,
            "grain_track_energy": grain_energy,
            "bed_track_energy": bed_energy,
        }

    def _setdown_track(self, obs, n):
        events = [event for event in obs.events
                  if event.event_role == "set_down"]
        if not events:
            return np.zeros(n, dtype=np.float64), 0
        track = self._container_contact(
            obs, events, "table", phase_seed=obs.seed + 13)
        return track, len(events)

    def _limit_granular_pressure(self, pressure, obs):
        if "grain_contacts" in obs.scene_bodies:
            pressure = limit_deformation_work(
                pressure, obs, SR, GLOBAL_MIC_GAIN)
        return _headroom(pressure)


def _headroom(pressure):
    """Causal smooth knee, bit-exact below the 0.653 ceiling."""
    amplitude = np.abs(pressure)
    over = amplitude > 0.653
    if not np.any(over):
        return pressure
    limited = 0.653 + 0.100 * np.tanh((amplitude - 0.653) / 0.100)
    return np.where(over, np.sign(pressure) * limited, pressure)
