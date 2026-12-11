"""Volume-radiator fields for layered impact sources."""
from __future__ import annotations
import math
import numpy as np
from typing import NamedTuple

from ...core.constants import PI, RECEIVER_DISTANCE_M, RHO_AIR
from ..bodies import _body_material
from ..modal.shell import _shear_patch


class VolumeRadiator(NamedTuple):
    frequency_hz: float
    rt60_s: float
    pressure_per_n: float
    vent_time_s: float = 0.0
    puff_pa_per_n: float = 0.
    breath_band_hz: tuple[float, float] = (0., 0.)
    coherent_bandwidth_hz: float = math.inf


class _PoreFlow(NamedTuple):
    """Pore-jet speeds and the drained frame fraction of a layer."""

    fast_m_s: float
    slow_m_s: float
    fraction: float


def _pad_radiator(mat, geom, other, bank, patch):
    """Poisson expansion of a compressed pad drives shear at its perimeter."""
    j = bank.labels.index("pad_shear")
    depth, _, area = _shear_patch(geom, other)
    patch_share = min(1., patch/math.sqrt(area/PI))
    moving_area = (4/PI**2)*area*np.sinc(patch_share/2)**2
    aspect = depth/math.sqrt(area/PI)
    bulge = mat.poisson*aspect/math.hypot(1., aspect)
    pressure = (RHO_AIR*moving_area*bulge
                / (4*PI*bank.mass_kg[j]*RECEIVER_DISTANCE_M))
    freq = bank.frequency_hz[j]
    return VolumeRadiator(freq, bank.rt60_s[j], pressure,
                          coherent_bandwidth_hz=3.5*freq)


def _pore_flow(mat) -> _PoreFlow:
    """Fast and slow pore-jet speeds through the drained frame."""
    phi = mat.porosity_fibrous
    fast = mat.wave_speed_m_s*math.sqrt(2*phi/(1+phi)) if phi > 0.0 else 0.0
    slow = fast*math.sqrt(max(0.0, 1.0 - phi))
    return _PoreFlow(fast, slow, phi)


def _pore_traversal(mat, geom, area, flow):
    """Vent time, exposed jet band and its geometric-mean loss."""
    if flow.slow_m_s <= 0.0:
        # Zero-frame-fraction limit (phi -> 1) or zero porosity: no breath.
        return 0.0, (0.0, 0.0), 0.0
    path = math.sqrt(geom.dims_m[2]**2 + area/(6*PI))
    depth = geom.dims_m[2]
    band = (flow.slow_m_s/(2*PI*depth), flow.fast_m_s/(2*PI*depth))
    loss = (mat.loss_factor_eta
            * (math.sqrt(band[0]*band[1])/250.)**mat.eta_freq_exp)
    return path/flow.slow_m_s, band, loss


def _backed_layer_share(mat, geom, other, other_mat, patch, area, frame_mass):
    """Loaded-footprint share of a layer backed by an incident body's skin."""
    load_mat = other_mat if other_mat is not None else _body_material(other)
    c_layer = geom.dims_m[2]*(1-mat.poisson**2)/mat.contact_modulus_pa
    c_load = (2*other.radius_m*(1-load_mat.poisson**2)
              /load_mat.contact_modulus_pa)
    area_fraction = min(1., PI*patch**2/area)
    driving_mass = frame_mass + other.mass_kg*area_fraction
    return frame_mass/driving_mass * c_layer/(c_layer+c_load)


def _compression_radiator(mat, geom, other, local_mass, bank, patch,
                          other_mat):
    """Pore volume exhaust and breath of a compressed porous layer."""
    area = min(geom.area_m2, other.area_m2)
    # A linearly compressed layer carries generalized frame inertia
    # integral rho*(z/h)^2 dV; pore exhaust spreads over a depth transit.
    frame_mass = local_mass/3
    flow = _pore_flow(mat)
    vent_time, band, loss = _pore_traversal(mat, geom, area, flow)
    pressure = RHO_AIR*area/(4*PI*frame_mass*RECEIVER_DISTANCE_M)
    if geom.is_static:
        pressure *= _backed_layer_share(mat, geom, other, other_mat, patch,
                                        area, frame_mass)
    breathes = flow.slow_m_s > 0.0 and flow.fraction < 1.0
    breath = (pressure*(1-flow.fraction)*math.sqrt(flow.fraction*loss)
              if breathes else 0.0)
    return VolumeRadiator(bank.frequency_hz[0], bank.rt60_s[0], pressure,
                          vent_time, breath, band)


def _layer_radiators(mat, geom, other, local_mass, bank, patch, other_mat):
    """Pad and porous layers radiate one moving area each."""
    if "pad_shear" in bank.labels:
        return [_pad_radiator(mat, geom, other, bank, patch)]
    if "compression" in bank.labels:
        return [_compression_radiator(mat, geom, other, local_mass, bank,
                                      patch, other_mat)]
    return []


def _volume_radiators(mat, geom, other, local_mass, bank, patch,
                      other_mat=None):
    """The moving-area sources of a layer pressed against something.

    A sealed cavity is not a source. Its walls belong to the panels that
    enclose it, and the cavity has already entered their modal mass and
    stiffness, so the panel apertures carry all of it; the plan's
    enclosure budget then bounds the energy the whole surface may emit.
    A second volume source for the air would count the same motion twice.
    """
    return _layer_radiators(mat, geom, other, local_mass, bank, patch,
                            other_mat)
