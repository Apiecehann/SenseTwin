"""Liquid, bubble and air column radiation."""
from __future__ import annotations

import math
import numpy as np
from ...core.constants import AIR_IMPEDANCE, C_AIR
from ...material.si.catalog import resolve_si_material
from scipy.signal import lfilter

from .modes import band_filter


def entrained_bubbles(rate, power, lo, hi, exponent, gain, seed, sr, density, viscosity):
    """Stratified sampling of bubble births on the integrated entrainment clock."""
    if not len(rate):
        return []
    phase = np.cumsum(rate)/sr
    marks = np.random.default_rng(seed).random((math.ceil(phase[-1]), 2))
    at = np.searchsorted(phase, np.arange(len(marks)) + marks[:, 0], side="right")
    valid = at < len(rate)
    at = at[valid]
    radii = lo + (hi-lo)*marks[valid, 1]**exponent
    # The far-field amplitude scales with the square root of cavity volume.
    amplitudes = gain*(radii/hi)**1.5*np.sqrt(power[at])
    # For the linearized Rayleigh-Plesset oscillator each loss channel
    # takes its share of the initial energy in proportion to its decay rate.
    omega = math.sqrt(3*1.4*101325/density)/radii
    radiation = omega**2*radii/(2*1480.)
    thermal = .4*np.sqrt(2.2e-5*omega/2)/radii
    viscous = 2*viscosity*1.e-6/radii**2
    amplitudes *= np.sqrt(radiation/(radiation+thermal+viscous))
    # SDT's radius-to-pitch conversion assumes water. Match the Minnaert
    # frequency of the observed liquid at the native boundary.
    return list(zip(at/sr, radii*np.sqrt(density/998.), amplitudes))

def air_column_noise(noise, fill, height, radius, q, sr):
    """Narrowband jet pressure reflected by the moving pressure-release opening."""
    frequency = C_AIR/(4*(height*(1-np.clip(fill, 0., .98)) + .61*radius))
    phase = np.exp(2j*math.pi*np.cumsum(frequency)/sr)
    pole = math.exp(-math.pi*C_AIR/(4*(height+.61*radius)*q*sr))
    baseband = lfilter([1-pole], [1., -pole], noise*phase.conj())
    return (phase*baseband).real*math.sqrt(2*(1+pole)/(1-pole))

def surface_bubbles(power, rate, radius, density, viscosity, seed, sr):
    """Unit-power marked shot process of short, rising Minnaert pulses."""
    phase = np.cumsum(rate)/sr
    if not len(phase) or phase[-1] <= 0:
        return np.zeros_like(power)
    marks = np.random.default_rng(seed).random((math.ceil(phase[-1]), 2))
    births = np.searchsorted(phase, np.arange(len(marks))+marks[:, 0], side="right")
    result = np.zeros_like(power)
    for at, (_, mark) in zip(births, marks):
        if at >= len(rate):
            break
        r = radius*2**(mark-.5)
        frequency = math.sqrt(3*1.4*101325/density)/(2*math.pi*r)
        # Leakage at an open interface broadens a cavity to a few cycles.
        decay = frequency/4 + 2*viscosity*1.e-6/r**2
        t = np.arange(math.ceil(7*sr/decay))/sr
        pulse = np.exp(-decay*t)*np.sin(2*math.pi*frequency*t*(1+.04*decay*t))
        pulse *= math.sqrt(power[at]*sr/rate[at])/max(np.linalg.norm(pulse), 1.e-15)
        end = min(len(rate), at+len(pulse))
        result[at:end] += pulse[:end-at]
    return result

def film_drain(obs, sr):
    """Detach capillary drops as the released film accumulates gravitational work."""
    liquid = resolve_si_material(obs.primary_material)
    if not liquid.surface_tension_n_m:
        liquid = resolve_si_material("water")
    if not len(obs.power_w_48k):
        return np.zeros(obs.n_samples), 0
    density = liquid.density_kg_m3
    capillary = math.sqrt(liquid.surface_tension_n_m/(density*9.81))
    thread = min(capillary, obs.vessel_radius_m)
    # Fastest growing Rayleigh-Plateau wavelength encloses a drop of
    # radius 1.89 times the feeding thread radius.
    radius = 1.89*thread
    nu = obs.viscosity_cst*1.e-6
    sigma = liquid.surface_tension_n_m
    oh = nu*math.sqrt(density/(sigma*thread))
    height = obs.vessel_height_m
    fall = math.sqrt(2*height/9.81)
    volume = 4*math.pi*radius**3/3
    work = density*volume*9.81*height
    power = np.maximum(obs.power_w_48k, 0.)
    speed = power/(obs.mass_kg*9.81)
    thickness = np.minimum(thread, .94*capillary*(density*nu*speed/sigma)**(2/3))
    width = min(obs.specimen_dims_m[:2]) if obs.specimen_dims_m else obs.vessel_radius_m
    # A moving wet edge sweeps a strip of film. Limit both the volume
    # flux and the gravitational work available to each returning drop.
    flux = width*speed*thickness
    share = np.minimum(1., density*9.81*height*flux/np.maximum(power, 1.e-30))
    pinch_time = math.sqrt(density*thread**3/sigma)*(1+3*oh)
    rate = np.minimum(power*share/work, width/(9*thread)/(6*pinch_time))
    # As flux grows, neighbouring necks coalesce into a continuous ligament.
    # The wetted rim retains a film which continues draining after motion.
    relax = -math.expm1(-1/(sr*(fall+pinch_time)))
    stored_rate = lfilter([relax], [1., relax-1.], rate)
    dripping = stored_rate*np.clip(1.-rate/np.maximum(stored_rate, 1.e-12), 0., 1.)
    # A thinning thread sheds smaller drops than the full-flow ligament.
    # Two equal drops carry the same volume and gravitational work.
    count = np.diff(np.floor(np.cumsum(2*dripping)/sr), prepend=0.)
    impulses = np.zeros(obs.n_samples)
    delay = max(1, round(sr*fall))
    if delay < len(count):
        impulses[delay:] = np.sqrt(.5*count[:-delay]*work*sr)

    # Meniscus motion excites a band of damped capillary waves. The meter
    # sets their energy envelope, never the audio-frequency carrier.
    f_cap = math.sqrt(sigma/(density*thread**3))/(2*math.pi)
    noise = np.random.default_rng(obs.seed).uniform(-math.sqrt(3), math.sqrt(3), len(power))
    lower = max(80., 12*f_cap)
    upper = max(2*lower, 95*f_cap/(1+oh))
    texture = band_filter(noise, (lower, min(sr*.45, upper)), sr)
    z = math.sqrt(density*liquid.bulk_modulus_pa)
    transmission = 4*z*AIR_IMPEDANCE/(z+AIR_IMPEDANCE)**2
    surface_energy = 4*math.pi*radius**2*sigma
    surface_share = surface_energy/(surface_energy+work)/(1+oh)**2
    # The exposed moving contact line also releases surface work directly
    # into air during withdrawal, before the first drop can detach.
    line_work = np.minimum(power, math.pi*width*sigma*speed)
    film = texture*np.sqrt(AIR_IMPEDANCE/(4*math.pi)*(line_work+power*share*transmission))
    stream_power = np.zeros_like(power)
    stream_rate = np.zeros_like(rate)
    if delay < len(power):
        stream_power[delay:] = (power*share)[:-delay]
        stream_rate[delay:] = rate[:-delay]
    stream = band_filter(noise, (max(200., 12*f_cap), min(sr*.44, 100*f_cap)), sr)
    glugs = surface_bubbles(stream_power, np.minimum(90., 4*stream_rate), radius, density, obs.viscosity_cst, obs.seed+3, sr)
    film += math.sqrt(AIR_IMPEDANCE*surface_share/(4*math.pi))*(.75*stream*np.sqrt(stream_power)+.66*glugs)
    drips = liquid_entry(impulses, radius*2**(-1/3), density, obs.viscosity_cst, sr, surface_share)
    return film + drips, int(np.count_nonzero(impulses))

def liquid_entry(impulses, radius, density, viscosity, sr, surface_share=0.):
    """Air entrainment under a liquid surface, including viscous and radiation loss."""
    if not (math.isfinite(radius) and radius > 0.0 and math.isfinite(density) and density > 0.0):
        return np.zeros_like(impulses, dtype=np.float64)
    frequency = math.sqrt(3*1.4*101325/density)/(2*math.pi*radius)
    omega = 2*math.pi*frequency
    decay = 2*max(0.0, float(viscosity))*1.e-6/radius**2 + omega**2*radius/(2*1480.)
    # Thermal loss of the pulsating gas (air thermal diffusivity, m^2/s).
    decay += .4*math.sqrt(2.2e-5*omega/2)/radius
    transmission = 4*AIR_IMPEDANCE*density*1480/(AIR_IMPEDANCE+density*1480)**2
    transmission += (1-transmission)*surface_share
    gain = math.sqrt(AIR_IMPEDANCE*transmission/(4*math.pi))
    if decay / sr > 20.0 or frequency >= 0.5 * sr:
        # Sub-sample overdamped or unresolvable pulse collapses to a unit impulse.
        return gain * np.asarray(impulses, dtype=np.float64)
    n_t = max(3, min(int(math.ceil(sr * math.log(1000.0) / decay)), int(10 * sr)))
    t = np.arange(n_t, dtype=np.float64) / sr
    kernel = np.exp(-decay * t) * np.sin(omega * t)
    k_norm = float(np.linalg.norm(kernel))
    if k_norm <= 1.0e-30 or not math.isfinite(k_norm):
        return gain * np.asarray(impulses, dtype=np.float64)
    return gain * lfilter(kernel / k_norm, [1.], impulses)
