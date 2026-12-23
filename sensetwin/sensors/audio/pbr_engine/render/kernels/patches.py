"""Contact patch excitation, traction and renewal."""
from __future__ import annotations

import math
import numpy as np
from ...core.constants import AIR_IMPEDANCE, C_AIR
from ...physics.modal.plate import plate_work_fraction
from ...core.filters import lfilter

from .modes import band_filter


def asperity_excitation(speed, correlation_m, sr, seed):
    """Signed spatial Poisson arrivals, unit second moment while travelling."""
    occupancy = np.abs(speed)/(sr*correlation_m)
    # Independent thinning into opposing surface slopes. Multiple crossings
    # within one sample add in energy even above the sampling rate.
    positive, negative = np.random.SeedSequence(seed).spawn(2)
    counts = (np.random.default_rng(positive).poisson(occupancy/2)
              - np.random.default_rng(negative).poisson(occupancy/2))
    return counts/np.sqrt(np.maximum(occupancy, np.finfo(float).tiny))

def patch_excitation(speed, correlation, width, sr, seed):
    """Campbell-normalized shot noise summed across parallel surface tracks."""
    tracks = max(1.,width/correlation)
    return asperity_excitation(speed,correlation/tracks,sr,seed)

def spatial_renewal(travel, correlation, tracks, sr, speed, seed):
    """Net signed summit crossings on a stationary multitrack surface."""
    # Superposition of independent Poisson tracks is Poisson at their summed
    # spatial rate. One tile contains sorted junctions with opposing slopes.
    rng = np.random.default_rng(seed)
    cells = 16384
    sites = np.sort(rng.uniform(0, cells, size=cells))
    signs = np.ones(cells)
    signs[::2] = -1.
    rng.shuffle(signs)
    primitive = np.r_[0., np.cumsum(signs)]
    phase = travel*(tracks/correlation)
    count = primitive[np.searchsorted(sites, np.remainder(phase, cells))]
    arrivals = np.diff(count, prepend=primitive[np.searchsorted(sites, 0.)])
    occupancy = speed*tracks/(sr*correlation)
    return np.divide(arrivals, np.sqrt(occupancy), out=np.zeros_like(speed), where=occupancy>0)

def patch_traction(force, cutoff, sr):
    """Average the summit force over the current patch transit time."""
    corners = np.geomspace(1., .45*sr, 16)
    coord = np.interp(cutoff, corners, np.arange(len(corners)))
    traction = np.zeros(len(force))
    for index, hz in enumerate(corners):
        weight = np.maximum(0., 1.-np.abs(coord-index))
        if np.any(weight):
            alpha = -math.expm1(-2*math.pi*hz/sr)
            traction += weight*lfilter([alpha], [1., alpha-1.], force)
    return traction

def panel_work_share(moving, wall):
    """Equal tractions deliver power proportional to admittance."""
    moving_z = moving.density_kg_m3 * moving.wave_speed_m_s
    wall_z = wall.density_kg_m3 * wall.wave_speed_m_s
    return wall_z / (moving_z + wall_z)


def joint_panel_pressure(obs, moving, wall, work, sr):
    """Stick-slip work excites flexure of the mounted assembly."""
    from ...physics.bodies import BodyGeometrySpec
    from ...physics.body import compile_body_resonator
    from ...physics.slide.fields import aperture_radiation

    dims = obs.specimen_dims_m or obs.support_dims_m
    if dims is None:
        return np.zeros(obs.n_samples)
    length, width, depth = sorted(dims,reverse=True)
    # Distribute the authored mass over the faces of a hollow housing.
    area = 2*(length*width+depth*(length+width))
    gauge = min(depth,obs.mass_kg/(moving.density_kg_m3*area))
    bend = gauge*moving.wave_speed_m_s/math.sqrt(12*(1-moving.poisson**2))
    fundamental = math.pi*bend*(1/length**2+1/width**2)/2
    # The face loses spatial coherence above its acoustic half-wavelength.
    corner = np.clip(math.hypot(fundamental,C_AIR/(2*length)),60.,sr/6)
    correlation = np.clip(math.sqrt(moving.surface_roughness_m*min(gauge,width)),50.e-6,300.e-6)
    spacing = correlation/math.hypot(1,obs.contact_mu)
    excitation = patch_excitation(obs.slip_speed_48k,spacing,width,sr,obs.seed)
    low = max(30.,min(fundamental,corner/math.sqrt(2)))
    texture = band_filter(excitation*np.sqrt(work),(low,min(.45*sr,2*corner)),sr)
    housing = compile_body_resonator(
        moving,
        BodyGeometrySpec(moving.name, "flat_table", obs.mass_kg,
                         (length, width, gauge), gauge, "free"))
    efficiency = aperture_radiation(housing, corner)
    efficiency *= panel_work_share(moving, wall)
    efficiency *= plate_work_fraction(moving,gauge,obs.contact_kd or 0.)
    # Static bristle strain released on transition to dynamic friction.
    recoverable = 1-(moving.mu_dynamic/moving.mu_static)**2
    return texture*math.sqrt(AIR_IMPEDANCE*efficiency*recoverable/(4*math.pi))
