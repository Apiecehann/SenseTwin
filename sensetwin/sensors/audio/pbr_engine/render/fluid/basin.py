"""Fluid basin stir rendering."""
from __future__ import annotations
import math
import numpy as np
from ...core.constants import AIR_IMPEDANCE, SR
from typing import Any
from ...core.observation import CausalSceneObservation
from ..constants import GLOBAL_MIC_GAIN, _CAPTIVE_RELAXATION_S
from ..kernels.fluid import (
    air_column_noise,
    entrained_bubbles,
    film_drain,
    surface_bubbles,
)
from ..kernels.modes import band_filter
from scipy.signal import butter
from ...material.si.catalog import resolve_si_material
from scipy.signal import sosfilt


class FluidBasinMixin:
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
            transfer = math.sqrt(AIR_IMPEDANCE/(4*math.pi))
            cutoff = min(.43*SR, 7300*(2*mobility)**1.65)
            out += GLOBAL_MIC_GAIN*transfer*sosfilt(butter(2, max(220., cutoff), fs=SR, output="sos"), native)
            noise = np.random.default_rng(obs.seed ^ 0x4F).uniform(-math.sqrt(3), math.sqrt(3), n)
            z = math.sqrt(rho*liquid.bulk_modulus_pa)
            transmission = 4*z*AIR_IMPEDANCE/(z+AIR_IMPEDANCE)**2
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
