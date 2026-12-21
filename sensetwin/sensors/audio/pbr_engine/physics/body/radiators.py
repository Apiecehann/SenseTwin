"""Body resonator stages: radiation resistance, mouth and tabletop."""
from __future__ import annotations
import math
import numpy as np
from ...core.constants import AIR_IMPEDANCE, PI
from ..bank import ModalBank
from ..face_value import value as face_value
from ..faces import aperture
from ..listener import BodyRadiationGroup, BodyRadiationSource
from ..modal.plate import _participating_mass, _wood_axes
from ...core.flow import StageFinished
from .gains import aperture_radiation
from .families import TABLE_LABELS
from .loss import _nested_shell, _structural_loss

# A coherent mode whose pickup is its own face shape at the contact. The
# bench keeps its footprint average, and the wall junction and frame keep
# their measured seam/foot couplings rather than a free-mode value.
_SHAPE_PICKUP = frozenset({
    "plate", "plate_11", "cavity", "shell", "axial_shell", "axisymmetric",
    "floor", "support_heave", "support_rock", "tread_bend",
    "rod_bend", "rod_axial", "bend", "axial", "torsion", "weyl",
    "surface_wave", "spheroidal", "compression", "pad_shear",
})


def _coherent_pickup_shapes(state, phi):
    """Sample each coherent mode on the same face it radiates from."""
    radius = float(state.contact_radius_m or 0.0)
    for column, row in enumerate(state.modes):
        if _has_face_pickup(row):
            phi[:, column] = [face_value(row.face, point, radius)
                              for point in state.points]
    return phi


def _has_face_pickup(row):
    return row.face is not None and row.label in _SHAPE_PICKUP


def _transit_corner(state):
    speed = state.mat.wave_speed_m_s
    span = max(state.geom.dims_m)
    if state.heave and not state.resolved_contact:
        shear = math.sqrt(min(_wood_axes(state.mat)[1]))
        return math.hypot(state.heave, speed * shear / (2 * PI * span))
    return speed / (2 * span * math.sqrt(2 * (1 + state.mat.poisson)))


def _local_mass(state):
    if not state.contact_load:
        return state.body_mass
    load = state.contact_load[0]
    local = _participating_mass(state.mat, state.geom, load)
    return max(local, load.mass_kg) if state.geom.is_static else local


def _stage_mode_radiation(state):
    """Resolve modal radiation, mouth and tabletop."""
    state.f = np.array([row.hz for row in state.modes], dtype=float)
    state.mass = np.array([row.mass for row in state.modes], dtype=float)
    state.weights = np.array([row.weight for row in state.modes], dtype=float)
    if state.transit_band and state.f.size:
        # Local mobility weakens above the first transverse transit band.
        state.weights /= 1 + (state.f / _transit_corner(state))**2
    state.weights /= max(state.weights.sum(), 1.)
    phi = np.array([row.pickup for row in state.modes], dtype=float)
    phi = phi.T.reshape(len(state.points), len(state.modes))
    state.phi = _coherent_pickup_shapes(state, phi)
    state.local_mass = _local_mass(state)
    state.pickup = state.phi * .5 * np.sqrt(
        state.weights * state.mass / state.local_mass)
    state.tabletop = np.isin(
        np.asarray(state.labels, dtype=str), TABLE_LABELS)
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


def _radiating_resistance(state) -> None:
    """Resolve the mouth pickup; the aperture owns every resistance."""
    if np.any(state.mouth):
        _mouth_pickup(state)


def _radiation_loss(state) -> np.ndarray:
    """Radiated loss fraction of every mode, from the one aperture value."""
    radiation = aperture_radiation(state)
    state.radiation_gain = radiation.gain
    resistance = (4*PI*radiation.power/AIR_IMPEDANCE)
    state.radiation_resistance = resistance
    return np.divide(resistance, 2*PI*state.f*state.mass,
                     out=np.zeros_like(state.f),
                     where=(state.f > 0) & (state.mass > 0))


def _stage_radiation_terms(state):
    """Resolve radiation resistance and the loss it adds."""
    _radiating_resistance(state)
    eta_struct = _structural_loss(state)
    state.eta = eta_struct + _radiation_loss(state)
    state.rt = (np.log(1000.)/(PI*state.eta*state.f)
                if len(state.f) else np.zeros(0, dtype=float))
    if _nested_shell(state):
        # Leakage into air and rim support bounds the free shell lifetime.
        state.rt = np.minimum(state.rt, .26)


def _body_face_groups(state):
    """Group mode indices by the live face surface they share."""
    groups = {}
    for index, row in enumerate(state.modes):
        if row.face is not None:
            groups.setdefault(row.face.surface, []).append(index)
    return groups


def _body_radiation_group(state, indices) -> BodyRadiationGroup:
    """One face aperture with the compiler's row and mass scaling."""
    face = state.modes[indices[0]].face
    rows = [(state.modes[index].face.order,
             float(state.f[index]), float(state.mass[index]))
            for index in indices]
    return BodyRadiationGroup(
        aperture=aperture(face, rows),
        indices=tuple(indices),
        frequencies=tuple(float(state.f[index]) for index in indices),
        masses=tuple(float(state.mass[index]) for index in indices),
    )


def _body_radiation_source(state) -> BodyRadiationSource:
    """Group modes by the same live face, retaining their mass scaling."""
    records = [_body_radiation_group(state, indices)
               for indices in _body_face_groups(state).values()]
    return BodyRadiationSource(tuple(records), len(state.modes))


def _decay_times(state):
    if state.porous:
        # Enforce the measured pole Q and decay time.
        state.eta = np.maximum(state.eta, 1/2.2)
        state.rt = np.minimum(np.log(1000.)/(PI*state.eta*state.f), .018)
    if np.any(state.mouth):
        # Plane-wave boundary-layer attenuation in a circular tube (dry air at
        # room temperature), plus power carried away through its open end.
        omega = 2*PI*state.f[state.mouth]
        viscothermal_rate = (np.sqrt(1.5e-5 * omega / 2) / state.x
                             * (1 + .4 / math.sqrt(.71)))
        rate = (viscothermal_rate
                + state.radiation_resistance[state.mouth]
                / (2*state.mass[state.mouth]))
        state.rt[state.mouth] = np.log(1000.)/rate


def _stage_resistance(state):
    """Retain the physical radiation loss in each mode's own coordinates."""
    _decay_times(state)
    state.eta = np.log(1000.) / (PI * state.f * state.rt)
    gain = state.radiation_gain
    wavevectors = None
    if any(row.wavenumbers is not None for row in state.modes):
        wavevectors = np.array([
            row.wavenumbers or (0., 0.) for row in state.modes])
    bank = ModalBank(state.f, state.rt, state.mass, gain, state.pickup,
                     state.labels, state.eta, plate_wavenumbers=wavevectors,
                     encloses_air=state.enclosed,
                     radiation_source=_body_radiation_source(state),
                     radiation_resistance=state.radiation_resistance)
    raise StageFinished(bank)
