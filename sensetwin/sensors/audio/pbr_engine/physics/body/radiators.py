"""Body resonator stages: radiation resistance, mouth and tabletop."""
from __future__ import annotations
import math
from collections import defaultdict
import numpy as np
from ...core.constants import AIR_IMPEDANCE, C_AIR, PI
from ..bank import ModalBank
from ..modal.plate import (
    _participating_mass,
    _plate_phi,
    _table_modes,
    _wood_axes,
)
from ..radiation import PlateAperture
from ...core.flow import StageFinished
from .loss import _nested_shell, _resting_cylinder, _structural_loss

# Panel bodies whose modes are simply supported or clamped rectangular
# plates, so their radiation has an exact Rayleigh aperture.
PLATE_BODIES = frozenset({
    "flat_plate", "flat_table", "isotropic_plate", "orthotropic_plate",
})


def _stage_mode_radiation(state):
    """Resolve modal radiation, mouth and tabletop."""
    state.f = np.array([row[1] for row in state.modes], dtype=float)
    state.mass = np.array([row[3] for row in state.modes], dtype=float)
    state.weights = np.array([row[4] for row in state.modes], dtype=float)
    if state.geom.shape in {"solid_block", "flat_plate", "stair_tread", "wire_rack"} and state.f.size:
        # Local mobility weakens above the first transverse transit band.
        corner = state.mat.wave_speed_m_s/(2*max(state.geom.dims_m)*math.sqrt(2*(1+state.mat.poisson)))
        if "support_heave" in state.labels and not state.resolved_contact:
            shear_band = state.mat.wave_speed_m_s*math.sqrt(min(_wood_axes(state.mat)[1]))/(2*PI*max(state.geom.dims_m))
            corner = math.hypot(state.heave, shear_band)
        state.weights /= 1+(state.f/corner)**2
    state.weights /= max(state.weights.sum(), 1.)
    state.phi = np.array([row[2] for row in state.modes], dtype=float).T.reshape(len(state.points), len(state.modes)) if state.modes else np.empty((len(state.points), 0))
    state.local_mass = _participating_mass(state.mat, state.geom, state.contact_load[0]) if state.contact_load else state.body_mass
    if state.geom.is_static and state.contact_load:
        state.local_mass = max(state.local_mass, state.contact_load[0].mass_kg)
    state.pickup = state.phi * .5*np.sqrt(state.weights*state.mass/state.local_mass) if state.modes else state.phi
    areas = np.array([row[6] for row in state.modes], dtype=float)
    state.ka = 2*PI*state.f*np.sqrt(areas/PI)/C_AIR
    state.sigma = state.ka**2/(1+state.ka**2)
    velocity_fraction = 1. if state.porous and state.geom.support_boundary == "table_resting" else 1-state.mat.porosity_fibrous
    state.resistance = AIR_IMPEDANCE*areas*state.sigma*state.weights*velocity_fraction**2
    base_motion = np.isin(state.labels, ("support_heave","support_rock"))
    state.resistance[base_motion] = AIR_IMPEDANCE*areas[base_motion]*state.sigma[base_motion]*velocity_fraction**2
    if state.geom.shape == "flat_plate" and not state.backed_rubber:
        # Each lobe radiates across its area. The excitation weights have
        # already partitioned the impulse between the modes.
        state.resistance = AIR_IMPEDANCE*areas*state.sigma*velocity_fraction**2
    state.tabletop = np.asarray(state.labels, dtype=str) == "table"
    if np.any(state.tabletop) and state.table_mat is not None:
        vf_table = 1. - state.table_mat.porosity_fibrous
        state.resistance[state.tabletop] = AIR_IMPEDANCE*areas[state.tabletop]*state.sigma[state.tabletop]*vf_table**2
    state.mouth = np.asarray(state.labels, dtype=str) == "air_column"


def _mouth_piston_mass(state, floor_stock) -> float:
    """Floor disk inertance plus whatever the resting foot carries."""
    base = 4/3*floor_stock
    if state.geom.support_boundary != "table_resting":
        return base
    share = max(0., state.geom.mass_kg-floor_stock)/3
    if state.support_table is None:
        return base + share
    state.depth = min(state.support_table.dims_m[2],
                      math.sqrt(state.floor_area/PI))
    table = (state.table_mat.density_kg_m3*state.floor_area
             *state.depth/3)
    return base + share + table


def _rescale_floor_pickup(state, piston_mass) -> None:
    """Backing motion is local to the foot, so floor modes share the piston."""
    floor = np.asarray(state.labels) == "floor"
    state.pickup[:, floor] *= np.sqrt(
        state.mass[floor]/(state.mass[floor]+piston_mass))


def _throat_piston(state, piston_mass) -> float:
    """Mouth velocity ratio of the floor piston."""
    piston = 4*state.mass[state.mouth]/(
        PI*(piston_mass+2*state.mass[state.mouth]))
    if state.geom.support_boundary != "table_resting":
        return piston
    # The 4/3 floor inertance is referred to mean disk velocity (mean square
    # 1/3, squared mean 1/4). Continuity transfers this velocity to the
    # larger mouth through their area ratio.
    return piston*state.floor_area/(PI*state.x*state.x)


def _mouth_pickup(state) -> None:
    """Refer the mouth modes to the piston and the floor modes to the base."""
    floor_stock = (state.mat.density_kg_m3*state.floor_area
                   *state.geom.wall_thickness_m)
    piston_mass = _mouth_piston_mass(state, floor_stock)
    if state.geom.support_boundary == "table_resting":
        _rescale_floor_pickup(state, piston_mass)
    piston = _throat_piston(state, piston_mass)
    state.pickup[:, state.mouth] = state.phi[:, state.mouth]*np.minimum(
        piston, .5*np.sqrt(state.weights[state.mouth]
                           *state.mass[state.mouth]/state.local_mass))


def _floor_radiation(state) -> None:
    """Parabolic floor deflection and its rim-driven wall motion."""
    floor = np.asarray(state.labels, dtype=str) == "floor"
    # Mean of the parabolic floor deflection across the disk reduces the
    # effective radiating area by 1/2.
    state.resistance[floor] *= .25
    if not (_resting_cylinder(state) and np.any(floor)):
        return
    # The floor and wall share the lowest axisymmetric coordinate. Its rim
    # slope is 2/R. Wall motion z*exp(-z/L) per unit rotation has squared
    # integral L^3/4 on a tall shell.
    state.length = math.sqrt(state.x*state.z)/(
        3*(1-state.mat.poisson**2))**.25
    h = 2*state.y/state.length
    integral = state.length**3/4*(1-math.exp(-h)*(1+h+h*h/2))
    side_area = 2*PI*state.x*(2/state.floor_r)**2*integral
    j = np.flatnonzero(floor)[0]
    state.resistance[j] += (AIR_IMPEDANCE*side_area*state.sigma[j]
                            *state.weights[j])


def _radiating_resistance(state) -> None:
    """Radiation resistance of the mouth, normal shell and floor."""
    if np.any(state.mouth):
        _mouth_pickup(state)
    ka = state.ka[state.mouth]
    state.resistance[state.mouth] = (
        AIR_IMPEDANCE*state.radiation_area*ka**2/(4+ka**2))
    if state.normal_area_ratio != 1.:
        shell = np.isin(state.labels, ("shell", "axial_shell"))
        state.resistance[shell] *= state.normal_area_ratio
    if state.geom.shape == "open_cyl_vessel":
        _floor_radiation(state)


def _orders_by_frequency(state):
    """Panel modal indices, in the order the mode families were added."""
    orders = defaultdict(list)
    for m, n, hz in _table_modes(state.mat, state.geom):
        orders[hz].append((m, n))
    return orders


def _plate_gain(state):
    """Complex one-metre gain of a panel body per unit modal velocity.

    The aperture is mass-normalized, while the bank stores physical modal
    inertia, so the gain is scaled back by the square root of each mode's
    inertia. ``None`` means this body is not a panel, or carries a mode family
    without an aperture, and keeps the area-efficiency estimate.
    """
    if state.geom.shape not in PLATE_BODIES or not state.modes:
        return None
    if any(label != "plate" for label in state.labels):
        return None
    orders = _orders_by_frequency(state)
    rows = []
    for row in state.modes:
        order = orders[row[1]].pop(0) if orders.get(row[1]) else None
        if order is None:
            return None
        rows.append((order[0], order[1], row[1], row[3]))
    aperture = PlateAperture(
        state.geom.dims_m, rows,
        lambda points, m, n: _plate_phi(state.geom, points, m, n),
    )
    return aperture.gain_modal()*np.sqrt(state.mass)


def _radiation_loss(state) -> np.ndarray:
    """Radiated loss fraction of every mode.

    A panel body radiates through its complex aperture; every other family
    keeps the area-efficiency estimate until it gains one.
    """
    state.radiation_gain = _plate_gain(state)
    resistance = state.resistance_power
    if state.radiation_gain is not None:
        resistance = 4*PI*np.abs(state.radiation_gain)**2/AIR_IMPEDANCE
    return np.divide(resistance, 2*PI*state.f*state.mass,
                     out=np.zeros_like(state.f),
                     where=(state.f > 0) & (state.mass > 0))


def _stage_radiation_terms(state):
    """Resolve radiation area, resistance and wall terms."""
    _radiating_resistance(state)
    state.resistance_power = state.resistance.copy()
    if _resting_cylinder(state):
        state.wall = np.isin(state.labels, ("shell", "axial_shell",
                                            "wall_junction", "air_column",
                                            "floor"))
        state.resistance_power[state.wall] *= np.maximum(
            0.0, 1.0 + np.sinc(4.0*state.f[state.wall]
                               *state.geom.dims_m[1]/C_AIR))
    eta_struct = _structural_loss(state)
    state.eta = eta_struct + _radiation_loss(state)
    state.rt = (np.log(1000.)/(PI*state.eta*state.f)
                if len(state.f) else np.zeros(0, dtype=float))
    if _nested_shell(state):
        # Leakage into air and rim support bounds the free shell lifetime.
        state.rt = np.minimum(state.rt, .26)


def _pressure_gain(state) -> np.ndarray:
    """Real area-efficiency gain of a body without a modal aperture."""
    damping = (2*state.mass*np.log(1000.)/state.rt
               if len(state.f) else np.zeros(0, dtype=float))
    resistance_bounded = np.minimum(state.resistance_power, damping)
    pressure_norm = max(1., float(np.sum(np.divide(resistance_bounded, damping, out=np.zeros_like(damping), where=damping > 0))))
    gain = np.sqrt(AIR_IMPEDANCE/(4*PI)*resistance_bounded/pressure_norm)
    if np.any(state.tabletop) and state.support_table is not None:
        # Solid-angle focusing into upper hemisphere (2*pi) at high ka; total radiated power stays bounded.
        ka_table = 2*PI*state.f[state.tabletop]*state.support_table.radius_m/C_AIR
        gain[state.tabletop] *= np.sqrt(1. + ka_table**2/(1.+ka_table**2))
    if state.geom.shape == "open_cyl_vessel" and state.geom.support_boundary == "table_resting":
        # Upper-hemisphere solid-angle focusing factor (sqrt(2) for 2*pi vs 4*pi);
        # interference factor (1 + sinc(4*f*H/c)) is already inside resistance_bounded!
        state.wall = np.isin(state.labels, ("shell", "axial_shell", "wall_junction", "air_column", "floor"))
        gain[state.wall] *= math.sqrt(2.0)
    return gain


def _stage_resistance(state):
    """Resolve resistance limits and radiator pickups."""
    if state.porous:
        # Enforce the measured-amplitude pole Q as well as the loss-factor bound.
        state.eta = np.maximum(state.eta, 1/2.2)
        state.rt = np.minimum(np.log(1000.)/(PI*state.eta*state.f), .018)
    if np.any(state.mouth):
        # Plane-wave boundary-layer attenuation in a circular tube (dry air at
        # room temperature), plus power carried away through its open end.
        omega = 2*PI*state.f[state.mouth]
        viscothermal_rate = np.sqrt(1.5e-5*omega/2)/state.x*(1+.4/math.sqrt(.71))
        rate = viscothermal_rate + state.resistance[state.mouth]/(2*state.mass[state.mouth])
        state.rt[state.mouth] = np.log(1000.)/rate
    if len(state.f):
        state.eta = np.log(1000.)/(PI*state.f*state.rt)
    gain = state.radiation_gain
    if gain is None:
        gain = _pressure_gain(state)
    wavevectors = (np.array([row[7] or (0., 0.) for row in state.modes])
                   if any(row[7] is not None for row in state.modes) else None)
    raise StageFinished((ModalBank(state.f, state.rt, state.mass, gain, state.pickup, state.labels, state.eta, plate_wavenumbers=wavevectors)))
