"""Slide plan field helpers and the compiled slide record."""
from __future__ import annotations
import numpy as np
from ...core.constants import AIR_IMPEDANCE, C_AIR, PI
from dataclasses import dataclass
from ..bank import ModalBank
from ..bodies import BodyGeometrySpec, _body_material
from ..body import compile_body_resonator
from ..contact import _contact_radius, hertz_duration, reduced_modulus
from ..modal.plate import _plate_scale, _table_modes, plate_work_fraction


@dataclass(frozen=True)
class CompiledSlidePlan:
    mu: float
    strip: str
    roughness_m: float
    grain_depth: float
    cutoff_hz: float
    pressure_per_sqrt_w: float
    receiver: ModalBank
    structural_share: float
    baffle_radius_m: float
    rolling_work_fraction: float = 1.
    bump_slope: float = 0.
    pressure_corner_hz: float = 0.
    normal_pressure_per_sqrt_w: float = 0.
    plate_work_share: float = 1.
    click_corner_hz: float = 0.
    click_share: float = 0.
    correlation_m: float = 0.
    roll_radius_m: float = 0.
    roll_slope: float = 0.
    edge_pressure_per_sqrt_w: float = 0.
    slider: ModalBank | None = None
    slider_share: float = 0.
    hertz_m_per_cuberoot_n: float = 0.
    footprint_width_m: float = 0.
    reference_load_n: float = 0.
    release_corner_hz: float = 0.
    summit_hertz_m_per_cuberoot_n: float = 0.
    surface_profiles: tuple = ()
    pressure_credit_per_w: float | None = None

def _slide_plate_efficiency(mat, geom, cutoff):
    # Band-averaged plate point impedance, 8 sqrt(D rho h), in N s/m.
    h = geom.wall_thickness_m or geom.dims_m[2]
    z_plate = 8*mat.density_kg_m3*h*_plate_scale(mat, h)
    total = weight_sum = 0.
    for m, n, hz in _table_modes(mat, geom):
        # In one lobe the mean squared normal velocity of sin(mx) sin(ny)
        # is 1/4 of its antinode value. Opposed lobes lose far-field coherence.
        area = geom.area_m2/(4*m*n)
        ka_sq = (2*PI*hz/C_AIR)**2 * area/PI
        z_air = AIR_IMPEDANCE*area*ka_sq/(4*(1+ka_sq))
        weight = 1/(1+(hz/cutoff)**8)  # fourth-order filter power
        total += weight*4*z_air*z_plate/(z_air+z_plate)**2
        weight_sum += weight
    return total/weight_sum if weight_sum else 0.


def _patch_average(hz, frequency, efficiency, valid):
    weight = 1.0 / (1.0 + (hz / max(float(frequency), 1.0)) ** 8)
    weight = np.where(valid, weight, 0.0)
    if weight.sum() <= 0.0:
        return 0.0
    return float(np.sum(weight * efficiency) / np.sum(weight))


def edge_radiation(bank, frequency, resistance):
    """A mixed blade bank retains both physical faces' loaded decay."""
    if resistance is None:
        return aperture_radiation(bank, frequency)
    hz = bank.frequency_hz
    total = 2 * PI * hz * bank.mass_kg * bank.loss_eta
    return _patch_average(hz, frequency, resistance / total, total > 0)


def aperture_radiation(bank, frequency):
    """Band-averaged fraction of a bank's stored energy that leaves the face.

    Every mode uses its own aperture gain and loss; the patch filter weights
    the modes around the contact corner, so a single nodal mode cannot zero
    the edge share.
    """
    if not len(bank.frequency_hz):
        return 0.0
    hz = np.asarray(bank.frequency_hz, dtype=float)
    mass = np.asarray(bank.mass_kg, dtype=float)
    gain = np.abs(np.asarray(bank.radiation_gain, dtype=complex))
    eta = np.asarray(bank.loss_eta, dtype=float)
    valid = (hz > 0.0) & (mass > 0.0)
    if not np.any(valid):
        return 0.0
    radiated = np.zeros_like(hz)
    radiated[valid] = 4.0 * PI * gain[valid] ** 2 / AIR_IMPEDANCE
    eta_rad = np.divide(radiated, 2.0 * PI * hz * mass,
                        out=np.zeros_like(hz), where=valid)
    structural = np.maximum(eta - eta_rad, 1.0e-9)
    resistance = 2.0 * PI * hz * mass * structural
    total = radiated + resistance
    efficiency = np.divide(radiated, total, out=np.zeros_like(hz),
                           where=total > 0.0)
    return _patch_average(hz, frequency, efficiency, valid)
