"""Impact plan field helpers and compiled plan records."""
from __future__ import annotations
import math
import numpy as np
from ...core.constants import PI
from dataclasses import dataclass, field
from ..bank import ModalBank
from ..contact import ContactLaw, is_shell_contact_model
from .volume import VolumeRadiator, _volume_radiators  # noqa: F401


@dataclass(frozen=True)
class ImpactEvent:
    time_s: float
    v_impact_m_s: float
    point_b: tuple[float, float, float] = (0., 0., 0.)
    energy_j: float | None = None
    point_a: tuple[float, float, float] | None = None
    a_on_support: bool = False
    contact_kd: float | None = None
    measured_load: tuple[float,float,float] | None = None
    load_intervals: tuple[tuple[float,float,float,float], ...] = ()
    # Optional world/group-frame acoustic anchor, independent of local modal
    # sampling coordinates in point_a/point_b.
    position_m: tuple[float, float, float] | None = None
    normal: tuple[float, float, float] | None = None

@dataclass(frozen=True)
class CompiledContact:
    time_s: float
    velocity_m_s: float
    mass_eff_kg: float
    law: ContactLaw
    cutoff_hz: float
    direct_pa_per_n_s: float    # Pa/N for measured resolved, Pa/(N/s) legacy
    texture_pa_per_n: float
    puff_pa_per_n: float
    volume_radiators: tuple[VolumeRadiator, ...]
    skin_pa_per_n: float = 0.
    panel_fronts: tuple[tuple[float,float,float], ...] = ()
    measured_load: tuple[float,float,float] | None = None
    load_intervals: tuple[tuple[float,float,float,float], ...] = ()
    engaged_radius_m: float = 0.
    slab_contact_shape: np.ndarray | None = field(default=None, repr=False, compare=False)
    drive_scale: float = 1.0
    # World/group-frame source anchor and opposite contact endpoint. Local
    # points still drive modal sampling; these place acoustic propagation.
    position_m: tuple[float, float, float] | None = None
    point_a_m: tuple[float, float, float] | None = None
    # Derived free-field piston cutoff; zero keeps the legacy dipole.
    direct_cutoff_hz: float = 0.0
    normal: tuple[float, float, float] | None = None

@dataclass(frozen=True)
class CompiledImpactPlan:
    body_a: ModalBank
    body_b: ModalBank
    contacts: tuple[CompiledContact, ...]
    acoustic_transit_s: float
    resolved_contact: bool = False
    punch_mass_kg: float = 0.
    enclosure_work_j: tuple[float, ...] = ()
    # The bank each event's measured-load tail acts on, when the events are
    # rendered as separate groups instead of one second bank.
    receiver_banks: tuple[ModalBank, ...] = field(default=(), repr=False)

def _receptance(hz, drive, tau: float) -> float:
    """A body's driving-point receptance at the pulse bandwidth.

    A bank states, for every mode, how strongly a force at a contact point
    excites it. A short pulse cannot wait for the whole body, so each mode
    answers at ``2 pi / tau`` and the sum is the surface's series compliance.
    """
    omega = 2 * PI * np.asarray(hz, dtype=float)
    return float(np.sum(np.asarray(drive, dtype=float)**2
                        / (omega**2 + (2 * PI / tau) ** 2)))


def _surface_compliance(mat, geom, point, tau, resolved):
    if (geom.contact_model == "bowl"
            and geom.support_boundary != "nested_in_vessel"):
        # A shallow cap deflects under a local transverse force. Opposed
        # conformal shells are handled separately from a point on dishware.
        r, h, gauge = geom.dims_m
        curvature_radius = (r*r+h*h)/(2*h)
        bending = mat.youngs_pa*gauge**3/(12*(1-mat.poisson**2))
        # A short pulse launches a bending wave before the entire cap can
        # deflect. Infinite-plate driving-point impedance is 8 sqrt(D rho h).
        spring = 8*math.sqrt(bending*mat.youngs_pa*gauge)/curvature_radius
        impedance = 8*math.sqrt(bending*mat.density_kg_m3*gauge)
        return 1/(spring + impedance*2*PI/tau) if resolved else 1/spring
    return 0.

def _displaced_volume_per_kg(geom, material):
    if geom.is_static:
        return 0.
    model = geom.contact_model
    if is_shell_contact_model(model):
        share, volume = _shell_displacement(geom, model)
    else:
        share, volume = 1., _solid_displacement(geom, material, model)
    return math.sqrt(share)*_specific_volume(geom, material, volume)


def _specific_volume(geom, material, volume):
    if volume > 0 and geom.mass_kg > 0:
        return volume/geom.mass_kg
    return 1/material.density_kg_m3


def _solid_displacement(geom, material, model):
    functions = {
        "sphere": _sphere_volume,
        "cylinder": _cylinder_volume,
        "rack": _rack_volume,
        "box": _box_volume,
    }
    function = functions.get(model, _block_volume)
    return function(geom, material)


def _sphere_volume(geom, material):
    x, _, _ = geom.dims_m
    return 4*PI*x**3/3


def _cylinder_volume(geom, material):
    x, y, _ = geom.dims_m
    return PI*x*x*y


def _rack_volume(geom, material):
    x, y, _ = geom.dims_m
    return PI*(y/2)**2*x


def _box_volume(geom, material):
    # Sum disjoint pairs of wall slabs, including the solid limit. Avoid
    # subtracting nearly equal outer and inner volumes for very thin walls.
    x, y, z = geom.dims_m
    dx, dy, dz = (min(side, 2*geom.wall_thickness_m) for side in (x, y, z))
    walls = dx*y*z + (x-dx)*dy*z + (x-dx)*(y-dy)*dz
    return min(walls, geom.mass_kg/material.density_kg_m3)


def _block_volume(geom, material):
    x, y, z = geom.dims_m
    return x*y*z


def _shell_displacement(geom, model):
    # The cavity is open to air. Use solid wall and floor displacement.
    x, y, z = geom.dims_m
    share = min(1., z/x)
    volume = (PI*(x*x+y*y)*z if model == "bowl" else
              PI*(geom.floor_radius_m or x)**2*geom.wall_thickness_m
              + 2*PI*x*y*z)
    return share, volume

def _dipole_cross_integral(alpha: float) -> float:
    """Broadband pulse-averaged spherical dipole cross-term (1/3) * exp(-0.3 * alpha^2).

    Matches the exact leading quadrupole expansion (1/3 - alpha^2/10) as alpha -> 0
    for equal-and-opposite colliding dipoles, and decays smoothly to the incoherent
    limit 0 for large center separation without monochromatic standing-wave peaks.
    """
    a = float(alpha)
    return (1.0 / 3.0) * math.exp(-0.3 * a * a)
