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
from .kernels.grain_render import render_grains
from dataclasses import replace
from ..material.si.catalog import resolve_si_material


class GranularMixin:
    def _render_granular_flow(self, obs: CausalSceneObservation) -> tuple[np.ndarray, dict[str, Any]]:
        n = obs.n_samples
        sub = obs.granular_submode

        if sub == "water_plunge" and "grain_contacts" not in obs.scene_bodies:
            visc_plunge = max(float(obs.viscosity_cst), 0.8)
            out_fluid = GLOBAL_MIC_GAIN*math.sqrt(AIR_IMPEDANCE/(4*math.pi))*self._call_fluid_c(
                power_w=obs.power_w_48k if len(obs.power_w_48k) else np.zeros(n),
                aux_power_w=np.zeros(n, dtype=np.float64),
                flow_mod=obs.flow_mod_48k,
                bubble_rate_hz=obs.bubble_rate_48k,
                fill_fraction=np.zeros(n, dtype=np.float64),
                min_r=0.0010,
                max_r=0.0038,
                exp_r=1.75,
                rise_f=0.15,
                visc_cst=visc_plunge,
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
            # Recompute dry chute Hertz duration against the solid cup/chute material (never inherit water tau_c_s).
            dry_evs = [replace(e, tau_c_s=None) for e in obs.events if e.event_role == "dry_chute_grain"]
            wet_evs = [e for e in obs.events if e.event_role != "dry_chute_grain"]
            grain = resolve_si_material(obs.primary_material)
            cup = resolve_si_material(obs.source_body_material or "ceramic")
            dims = obs.specimen_dims_m
            y_dry = grain_impacts(dry_evs,n,SR,replace(grain,grain_radius_m=obs.grain_radius_m or grain.grain_radius_m),
                                  cup,dims[0] if dims else 2*obs.vessel_radius_m,obs.vessel_floor_thickness_m,
                                  dims[1]/dims[0] if dims else 1.,
                                  GLOBAL_MIC_GAIN, obs.grain_mass_kg,
                                  phase_seed=obs.seed + 12)
            y_slap = self._water_entry(
                obs, wet_evs, resolve_si_material(obs.secondary_material))
            y_slap = y_slap * event_phases(obs.seed + 14, 1)[0]

            # Independent event processes carry independent zero/pi phases.
            y = np.tanh((out_fluid + y_dry + y_slap) / 0.95) * 0.95
            return y.astype(np.float32), {
                "mechanism": "granular_water_plunge",
                "dry_cup_grains": len(dry_evs),
                "surface_slaps": len(wet_evs),
                "entrained_bubbles": len(obs.droplet_events),
            }

        y_bed, y_grains, grain_meta = render_grains(obs, SR, GLOBAL_MIC_GAIN)
        setdown_evs = [e for e in obs.events if e.event_role == "set_down"]
        y_setdown = np.zeros(n, dtype=np.float64)
        if setdown_evs:
            y_setdown = self._container_contact(
                obs, setdown_evs, "table", phase_seed=obs.seed + 13)

        grain_e_tot = float(np.sum(y_grains ** 2)) / float(SR)
        bed_e_tot = float(np.sum(y_bed ** 2)) / float(SR)
        # Strictly causal per-sample headroom ceiling: bit-exact identity below 0.653,
        # smooth knee asymptotic to 0.753 so both 48 kHz and 24 kHz (including FIR overshoot on
        # sharp steps and impulsive glass-grain packets) stay strictly below 0.85 with zero lookahead.
        # The bed, impact stream and container process have no shared phase.
        y = np.tanh((y_bed + y_grains + y_setdown) / 0.95) * 0.95
        if "grain_contacts" in obs.scene_bodies:
            y = limit_deformation_work(y, obs, SR, GLOBAL_MIC_GAIN)
        ay = np.abs(y)
        over = ay > 0.653
        if np.any(over):
            y = np.where(over, np.sign(y) * (0.653 + 0.100 * np.tanh((ay - 0.653) / 0.100)), y)
        return y.astype(np.float32), {
            "mechanism": f"granular_{sub}",
            **grain_meta,
            "setdown_impacts": len(setdown_evs),
            "grain_track_energy": grain_e_tot,
            "bed_track_energy": bed_e_tot,
        }
