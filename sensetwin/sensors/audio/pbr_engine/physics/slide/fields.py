"""Slide plan field helpers and the compiled slide record."""
from __future__ import annotations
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
        z_air = AIR_IMPEDANCE*area*ka_sq/(1+ka_sq)
        weight = 1/(1+(hz/cutoff)**8)  # fourth-order patch filter, squared magnitude
        total += weight*4*z_air*z_plate/(z_air+z_plate)**2
        weight_sum += weight
    return total/weight_sum if weight_sum else 0.

def panel_radiation(material, dimensions, mass, frequency):
    """Fraction of stored flexural energy lost into air on a vibrating face."""
    length, width, gauge = sorted((float(d) for d in dimensions), reverse=True)
    if length <= 0.0 or width <= 0.0 or gauge <= 0.0 or mass <= 0.0 or frequency <= 0.0:
        return 0.0
    area = length * width / 4.0  # mean-square mode shape on a rectangular face
    ka2 = (2.0 * PI * frequency / C_AIR) ** 2 * area / PI
    radiation = AIR_IMPEDANCE * area * ka2 / (1.0 + ka2)
    modal_mass = min(float(mass), material.density_kg_m3 * length * width * gauge) / 4.0
    eta_eff = material.loss_factor_eta * (max(float(frequency), 1.0) / 250.0) ** material.eta_freq_exp
    internal = 2.0 * PI * frequency * modal_mass * eta_eff
    denom = radiation + internal
    return radiation / denom if denom > 0.0 else 0.0

def _panel_radiation_efficiency(mat, dims, mass, cutoff):
    """Resonant stored-energy flexural panel radiation efficiency for edge/curved-track excitation."""
    return panel_radiation(mat, dims, mass, cutoff)
