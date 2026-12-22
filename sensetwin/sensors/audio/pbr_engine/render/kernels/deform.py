"""Flexural release, shell buckling and sheet kernels."""
from __future__ import annotations

import math
import numpy as np
from ...core.constants import AIR_IMPEDANCE
from ...material.si.catalog import resolve_si_material
from ...core.filters import lfilter

from .modes import band_filter, modal_kernel
from .soft import _pulse_train


def surface_radiation_efficiency(material, area, gauge, frequency):
    """Radiated share of a bending patch from air and intrinsic resistance."""
    if area <= 0.0 or gauge <= 0.0 or frequency <= 0.0:
        return 0.0
    from ...physics.impact.radiation_steps import piston_radiation_resistance

    radiation = piston_radiation_resistance(area, frequency)
    modal_mass = material.density_kg_m3 * area * gauge / 4.0
    intrinsic = (2 * math.pi * frequency * modal_mass
                 * material.loss_factor_eta)
    return radiation / (radiation + intrinsic)


def flexural_release(events, n, sr, material, span, gauge, efficiency=None,
                      loss=None,
                      roots=(3.142, 5.22, 7.30, 9.39)):
    """A finite flexing strip radiates a short family of bending modes."""
    flex = gauge*material.wave_speed_m_s/math.sqrt(12*(1-material.poisson**2))
    modes = np.square(roots)*flex/(2*math.pi*span**2)
    if efficiency is None:
        efficiency = surface_radiation_efficiency(
            material, span * gauge, gauge, modes[0])
    rt = math.log(1000)/(math.pi*modes*(loss or material.loss_factor_eta))
    kernel = modal_kernel(modes, rt, (modes[0]/modes)**.65, sr)
    drive = _pulse_train(events, n, sr)
    return math.sqrt(AIR_IMPEDANCE*efficiency/(4*math.pi))*lfilter(kernel,[1.],drive)

def shell_buckling(obs, sr):
    mat = resolve_si_material("thin_polymer_shell")
    props = obs.scene_bodies.get("deforming_surface", {})
    gauge = props.get("thickness_m", .00035*props.get("stock_scale",1.))
    power = np.maximum(obs.power_w_48k, 0.) if len(obs.power_w_48k) else np.zeros(obs.n_samples)
    # The shell stores D*kappa**2*A/2 before a local dimple inverts.
    # Inverting a curved patch with radius comparable to its span costs O(D).
    rigidity = mat.youngs_pa*gauge**3/(12*(1-mat.poisson**2))
    # A local crease rotates only a fraction of a radian before snapping.
    crease_work = .5*rigidity*.30**2
    crossings = np.diff(np.floor(np.cumsum(power)/(sr*crease_work)), prepend=0.)
    scale = gauge/.00035
    work = .042*_pulse_train(obs.events, len(power), sr)**2 + .006*sr*crease_work*crossings
    # Independent crease faces lose phase coherence during inversion. Their
    # radiated intensities add over the short snap-through relaxation.
    rt = np.clip(.0026/math.sqrt(scale), .0015, .0035)
    loss = -math.expm1(-math.log(1.e6)/(sr*rt))
    intensity = lfilter([loss], [1., loss-1.], work)
    noise = np.random.default_rng(obs.seed).standard_normal(len(power))
    upper = min(.44*sr, 9500.*math.sqrt(scale))
    snap = band_filter(noise*np.sqrt(intensity+.0008*power), (min(upper/2, 1900.*math.sqrt(scale)), upper), sr)
    return math.sqrt(AIR_IMPEDANCE/(4*math.pi))*snap

def _sheet_kernel(material, tearing, sr, gauge_ratio=1.):
    # Nominal orthotropic sheet mode families; bending frequencies scale with
    # specific stiffness at fixed sheet gauge, crease span and boundary.
    if material.category == "paper":
        freq = [540, 1280, 2550, 4200, 6400] if tearing else [480, 1120, 2280, 3850, 5800]
        rt_ms, weights = [13, 9.5, 6.8, 4.6, 3], [.45, .80, 1., .72, .36]
        reference_speed = math.sqrt(3.2e9/780)
    else:
        freq, rt_ms, weights = [780, 1850, 3650, 5800], [11, 8, 5.5, 3.8], [.52, .92, 1., .58]
        reference_speed = math.sqrt(2.9e9/1340)
    scale = math.sqrt(material.youngs_pa/material.density_kg_m3)/reference_speed
    return modal_kernel(np.asarray(freq)*scale*math.sqrt(gauge_ratio), np.asarray(rt_ms)*.001/math.sqrt(gauge_ratio), np.asarray(weights), sr)
