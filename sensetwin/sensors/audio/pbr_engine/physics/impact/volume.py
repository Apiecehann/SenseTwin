"""Volume-radiator fields for baffled and layered impact sources."""
from __future__ import annotations
import math
import numpy as np
from typing import NamedTuple

from ...core.constants import C_AIR, PI, RHO_AIR
from ..bodies import _body_material
from ..modal.plate import _plate_area_mean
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


def _lid_whole(mat, geom, bank, j, label, area):
    """Whole-lid and cavity modes radiate across the full lid area."""
    return j, area, max(geom.dims_m[:2])


def _lid_half(mat, geom, bank, j, label, area):
    """Half-wave lid modes cover a third of the lid span."""
    mean = _plate_area_mean(geom, int(label[-2]), int(label[-1]))
    return j, geom.area_m2*mean, max(geom.dims_m[:2])/3


def _lid_frame(mat, geom, bank, j, label, area):
    """The glued frame radiates through its rail perimeter."""
    rail_area = 2*bank.mass_kg[j]/(mat.density_kg_m3*geom.wall_thickness_m)
    return j, 2*rail_area/PI, max(geom.dims_m[2], rail_area/geom.dims_m[2])


_LID_PORTS = {
    "plate_11": _lid_whole, "cavity": _lid_whole,
    "plate_31": _lid_half, "plate_13": _lid_half,
    "frame": _lid_frame,
}


def _box_port(mat, geom, bank, j, label, area):
    """Radiating area and span of one lid-cavity mode, if it radiates."""
    resolve = _LID_PORTS.get(label)
    if resolve is None:
        return None
    return resolve(mat, geom, bank, j, label, area)


def _box_ports(mat, geom, bank):
    """Radiating lid-cavity ports with their modal areas and spans."""
    area = _plate_area_mean(geom, 1, 1)*geom.area_m2
    ports = (_box_port(mat, geom, bank, j, label, area)
             for j, label in enumerate(bank.labels))
    return [port for port in ports if port is not None]


def _box_pressure_scale(bank, ports):
    """Cauchy-Schwarz bound on the coherent baffled lid pressure sum."""
    # A baffled source carries radiation resistance rho*(omega*A)^2/(2*pi*c).
    # Cauchy-Schwarz bounds the coherent sum by the modes' dissipated power
    # when sum(R_rad / R_loss) <= 1, including coincident frame modes.
    ratio = 0.
    for j, area, _ in ports:
        omega = 2*PI*bank.frequency_hz[j]
        loss = 2*math.log(1000)*bank.mass_kg[j]/bank.rt60_s[j]
        ratio += RHO_AIR*(omega*area)**2/(2*PI*C_AIR*loss)
    return 1/math.sqrt(max(1., ratio))


def _box_radiators(mat, geom, bank, event_index):
    """Baffled lid and frame volume sources of a closed hollow box."""
    ports = _box_ports(mat, geom, bank)
    pickup = bank.per_event_pickup_gains[event_index]
    scale = _box_pressure_scale(bank, ports)
    return [
        VolumeRadiator(
            bank.frequency_hz[j], bank.rt60_s[j],
            RHO_AIR*(pickup[j]*area/bank.mass_kg[j])/(2*PI)*scale,
            coherent_bandwidth_hz=min(3.5*bank.frequency_hz[j],
                                      C_AIR/(2*span)))
        for j, area, span in ports if pickup[j]*area != 0.
    ]


def _pad_radiator(mat, geom, other, bank, patch):
    """Poisson expansion of a compressed pad drives shear at its perimeter."""
    j = bank.labels.index("pad_shear")
    depth, _, area = _shear_patch(geom, other)
    patch_share = min(1., patch/math.sqrt(area/PI))
    moving_area = (4/PI**2)*area*np.sinc(patch_share/2)**2
    aspect = depth/math.sqrt(area/PI)
    bulge = mat.poisson*aspect/math.hypot(1., aspect)
    pressure = RHO_AIR*moving_area*bulge/(2*PI*bank.mass_kg[j])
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
    pressure = RHO_AIR*area/(2*PI*frame_mass)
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


def _volume_radiators(mat, geom, other, local_mass, bank, event_index,
                      patch, other_mat=None):
    # Baffled surface pressure at 1 m is rho_air * dU/dt /(2*pi).
    # Drive each moving area through its own force-to-acceleration transfer.
    if geom.shape == "closed_hollow_box":
        return _box_radiators(mat, geom, bank, event_index)
    return _layer_radiators(mat, geom, other, local_mass, bank, patch,
                            other_mat)
