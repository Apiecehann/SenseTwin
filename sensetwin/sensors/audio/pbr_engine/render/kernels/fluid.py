"""Liquid, bubble and air column radiation."""
from __future__ import annotations

import math
import numpy as np
from ...core.constants import AIR_IMPEDANCE, C_AIR
from ...material.si.catalog import resolve_si_material
from ...core.filters import lfilter

from .modes import band_filter
from .phases import event_phases


def _valid_input(values, name):
    values = np.asarray(values)
    if not np.isfinite(values).all() or np.any(values < 0.):
        raise ValueError(f"Invalid fluid {name}")


def _births(rate, power, seed, sr):
    """Each pocket takes only the work since the previous birth."""
    _valid_input(rate, "bubble rate")
    _valid_input(power, "power")
    phase = np.cumsum(rate, dtype=float) / sr
    total = math.ceil(phase[-1]) if len(phase) else 0
    marks = np.random.default_rng(seed).random((total, 2))
    clock = np.arange(total) + marks[:, 0]
    at = np.searchsorted(phase, clock, side="right")
    at = at[at < len(rate)]
    supply = np.cumsum(np.where(rate > 0, power, 0.), dtype=float)
    energy = np.diff(supply[at], prepend=0.) / sr
    return at, marks[:len(at), 1], energy


def entrained_bubbles(rate, power, lo, hi, exponent, gain, seed, sr,
                      density, viscosity):
    """Stratify births on the integrated air capture clock."""
    at, mark, work = _births(rate, power, seed, sr)
    radii = lo + (hi-lo)*mark**exponent
    # The far-field amplitude scales with the square root of cavity volume.
    # For the linearized Rayleigh-Plesset oscillator each loss channel
    # takes its share of the initial energy in proportion to its decay rate.
    omega = math.sqrt(3*1.4*101325/density)/radii
    radiation = omega**2*radii/(2*1480.)
    thermal = .4*np.sqrt(2.2e-5*omega/2)/radii
    viscous = 2*viscosity*1.e-6/radii**2
    decay = radiation + thermal + viscous
    # Average cavity power over the observed entrainment interval.
    ticks = np.cumsum(rate > 0)
    span = np.diff(ticks[at], prepend=0)
    watts = np.divide(work*sr, span, out=np.zeros_like(work), where=span>0)
    amplitudes = gain*(radii/hi)**1.5*np.sqrt(watts*radiation/decay)
    amplitudes *= event_phases(seed ^ 0x51, len(at))
    # SDT's radius-to-pitch conversion assumes water. Match the Minnaert
    # frequency of the observed liquid at the native boundary.
    return list(zip(at/sr, radii*np.sqrt(density/998.), amplitudes))


def air_column_noise(noise, fill, height, radius, q, sr):
    """Jet pressure reflected by the moving pressure-release opening."""
    frequency = C_AIR/(4*(height*(1-np.clip(fill, 0., .98)) + .61*radius))
    phase = np.exp(2j*math.pi*np.cumsum(frequency)/sr)
    pole = math.exp(-math.pi*C_AIR/(4*(height+.61*radius)*q*sr))
    baseband = lfilter([1-pole], [1., -pole], noise*phase.conj())
    return (phase*baseband).real*math.sqrt(2*(1+pole)/(1-pole))


def surface_bubbles(power, rate, radius, density, viscosity, seed, sr):
    """Short rising Minnaert pulses excited by realized work."""
    births, marks, work = _births(rate, power, seed, sr)
    result = np.zeros_like(power, dtype=float)
    signs = event_phases(seed ^ 0x51, len(births))
    for at, mark, joules, sign in zip(births, marks, work, signs):
        r = radius*2**(mark-.5)
        frequency = math.sqrt(3*1.4*101325/density)/(2*math.pi*r)
        # Leakage at an open interface broadens a cavity to a few cycles.
        decay = frequency/4 + 2*viscosity*1.e-6/r**2
        t = np.arange(math.ceil(7*sr/decay))/sr
        pulse = np.exp(-decay*t)*np.sin(2*math.pi*frequency*t*(1+.04*decay*t))
        pulse *= sign*math.sqrt(joules*sr) / np.linalg.norm(pulse)
        end = min(len(rate), at+len(pulse))
        result[at:end] += pulse[:end-at]
    return result


def _arrival(values, delay):
    out = np.zeros_like(values)
    out[delay:] = values[:-delay]
    return out


def _falling(power, width, thread, pinch, fall, work, sr):
    # Excess flux coalesces immediately into a continuous ligament.
    rate = np.minimum(power/work, width/(9*thread)/(6*pinch))
    relax = -math.expm1(-1/(sr*(fall+pinch)))
    stored = lfilter([relax], [1., relax-1.], rate)
    # The retained film detaches as drops when the feed subsides.
    dripping = np.maximum(stored-rate, 0.)
    continuous = power - work*rate + work*np.minimum(stored, rate)
    delay = max(1, math.ceil(sr*fall))
    count = np.diff(np.floor(np.cumsum(2*dripping)/sr), prepend=0.)
    impulses = np.sqrt(.5*_arrival(count, delay)*work*sr)
    return _arrival(continuous, delay), _arrival(rate, delay), impulses


def film_drain(obs, sr):
    """Detach capillary drops from the lifted film."""
    _valid_input(obs.power_w_48k, "film power")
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
    power = np.asarray(obs.power_w_48k, dtype=float)
    speed = power/(obs.mass_kg*9.81)
    coating = .94*capillary*(density*nu*speed/sigma)**(2/3)
    thickness = np.minimum(thread, coating)
    width = min((obs.specimen_dims_m or (obs.vessel_radius_m,))[:2])
    # A moving wet edge sweeps a strip of film. Limit both the volume
    # flux and the gravitational work available to each returning drop.
    flux = width*speed*thickness
    line = np.minimum(power, math.pi*width*sigma*speed)
    lifted = np.minimum(power-line, density*9.81*height*flux)
    pinch_time = math.sqrt(density*thread**3/sigma)*(1+3*oh)
    # Meniscus motion excites a band of damped capillary waves. The meter
    # sets their energy envelope, never the audio-frequency carrier.
    f_cap = math.sqrt(sigma/(density*thread**3))/(2*math.pi)
    rng = np.random.default_rng(obs.seed)
    noise = rng.uniform(-math.sqrt(3), math.sqrt(3), len(power))
    lower = max(80., 12*f_cap)
    upper = max(2*lower, 95*f_cap/(1+oh))
    texture = band_filter(noise, (lower, min(sr*.45, upper)), sr)
    z = math.sqrt(density*liquid.bulk_modulus_pa)
    transmission = 4*z*AIR_IMPEDANCE/(z+AIR_IMPEDANCE)**2
    surface_energy = 4*math.pi*radius**2*sigma
    surface_share = surface_energy/(surface_energy+work)/(1+oh)**2
    # The exposed moving contact line also releases surface work directly
    # into air during withdrawal, before the first drop can detach.
    scale = AIR_IMPEDANCE/(4*math.pi)
    film = texture*np.sqrt(scale*(line + lifted*transmission))
    stream_power, stream_rate, impulses = _falling(
        lifted*(1-transmission), width, thread, pinch_time, fall, work, sr)
    band = max(200., 12*f_cap), min(sr*.44, 100*f_cap)
    stream = band_filter(noise, band, sr)
    glugs = surface_bubbles(
        stream_power, np.minimum(90., 4*stream_rate), radius, density,
        obs.viscosity_cst, obs.seed+3, sr)
    turbulent = .75*stream*np.sqrt(stream_power)+.66*glugs
    film += math.sqrt(scale*surface_share)*turbulent
    drips = liquid_entry(
        impulses, radius*2**(-1/3), density, obs.viscosity_cst,
        sr, surface_share)
    return film + drips, int(np.count_nonzero(impulses))


def _entry_valid(impulses, radius, density, viscosity, surface_share):
    _valid_input(np.array([radius, density, viscosity, surface_share]),
                 "entry parameters")
    if min(radius, density) == 0 or not np.isfinite(impulses).all():
        raise ValueError("Invalid liquid entry")


def liquid_entry(impulses, radius, density, viscosity, sr, surface_share=0.):
    """Liquid surface entry with viscous, thermal and radiation loss."""
    _entry_valid(impulses, radius, density, viscosity, surface_share)
    frequency = math.sqrt(3*1.4*101325/density)/(2*math.pi*radius)
    omega = 2*math.pi*frequency
    decay = 2*viscosity*1.e-6/radius**2 + omega**2*radius/(2*1480.)
    # Thermal loss of the pulsating gas (air thermal diffusivity, m^2/s).
    decay += .4*math.sqrt(2.2e-5*omega/2)/radius
    z = density*1480
    transmission = 4*AIR_IMPEDANCE*z/(AIR_IMPEDANCE+z)**2
    transmission += (1-transmission)*surface_share
    gain = math.sqrt(AIR_IMPEDANCE*transmission/(4*math.pi))
    if decay / sr > 20.0 or frequency >= 0.5 * sr:
        # Unresolvable pulses collapse to a unit impulse.
        return gain * np.asarray(impulses, dtype=np.float64)
    duration = math.log(1000.) / decay
    n_t = max(3, min(math.ceil(sr*duration), int(10 * sr)))
    t = np.arange(n_t, dtype=np.float64) / sr
    kernel = np.exp(-decay * t) * np.sin(omega * t)
    k_norm = float(np.linalg.norm(kernel))
    if not 0 < k_norm < math.inf:
        raise ValueError("Invalid liquid response")
    return gain * lfilter(kernel / k_norm, [1.], impulses)
