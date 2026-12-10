"""Impact plan field helpers and compiled plan records."""
from __future__ import annotations
import math
import numpy as np
from ...core.constants import PI
from ...core.shapes import SHELLS
from dataclasses import dataclass, field
from ..bank import ModalBank
from ..contact import ContactLaw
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

@dataclass(frozen=True)
class CompiledContact:
    time_s: float
    velocity_m_s: float
    mass_eff_kg: float
    law: ContactLaw
    cutoff_hz: float
    direct_pa_per_n_s: float    # pressure per (N/s)
    texture_pa_per_n: float
    puff_pa_per_n: float
    volume_radiators: tuple[VolumeRadiator, ...]
    skin_pa_per_n: float = 0.
    panel_fronts: tuple[tuple[float,float,float], ...] = ()
    measured_load: tuple[float,float,float] | None = None
    load_intervals: tuple[tuple[float,float,float,float], ...] = ()
    engaged_radius_m: float = 0.
    slab_contact_shape: np.ndarray | None = field(default=None, repr=False, compare=False)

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
    if geom.shape == "thin_bowl_shell" and geom.support_boundary != "nested_in_vessel":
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
    x, y, z = geom.dims_m
    share = 1.
    if geom.shape == "solid_sphere":
        volume = 4*PI*x**3/3
    elif geom.shape == "solid_cylinder":
        volume = PI*x*x*y
    elif geom.shape == "wire_rack":
        volume = PI*(y/2)**2*x
    elif geom.shape == "closed_hollow_box":
        # Sum disjoint pairs of wall slabs, including the solid limit. Avoid
        # subtracting nearly equal outer and inner volumes for very thin walls.
        dx, dy, dz = (min(side, 2*geom.wall_thickness_m) for side in (x, y, z))
        walls = dx*y*z + (x-dx)*dy*z + (x-dx)*(y-dy)*dz
        volume = min(walls, geom.mass_kg/material.density_kg_m3)
    elif geom.shape in SHELLS:
        # The cavity is open to air. Use solid wall and floor displacement.
        share = min(1., z/x)
        volume = (PI*(x*x+y*y)*z if geom.shape == "thin_bowl_shell" else
                  PI*(geom.floor_radius_m or x)**2*geom.wall_thickness_m + 2*PI*x*y*z)
    else:
        volume = x*y*z
    specific = volume/geom.mass_kg if volume > 0 and geom.mass_kg > 0 else 1/material.density_kg_m3
    return math.sqrt(share)*specific

def _dipole_cross_integral(alpha: float) -> float:
    """Broadband pulse-averaged spherical dipole cross-term (1/3) * exp(-0.3 * alpha^2).

    Matches the exact leading quadrupole expansion (1/3 - alpha^2/10) as alpha -> 0
    for equal-and-opposite colliding dipoles, and decays smoothly to the incoherent
    limit 0 for large center separation without monochromatic standing-wave peaks.
    """
    a = float(alpha)
    return (1.0 / 3.0) * math.exp(-0.3 * a * a)
