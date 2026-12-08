"""Impact plan field helpers and compiled plan records."""
from __future__ import annotations
import math
import numpy as np
from ...core.constants import C_AIR, PI, RHO_AIR
from typing import NamedTuple
from ...core.shapes import SHELLS
from dataclasses import dataclass, field
from ..bank import ModalBank
from ..bodies import BodyGeometrySpec, _body_material
from ..body import compile_body_resonator
from ..contact import (
    ContactLaw,
    _contact_radius,
    _hc_b_from_restitution,
    _restitution_from_hc_b,
    compute_two_body_contact_law,
    hertz_duration,
    reduced_modulus,
)
from ..modal.plate import (
    _lid_modal_mass,
    _participating_mass,
    _plate_area_mean,
    _plate_f,
    _plate_is_clamped,
    _plate_phi,
    _plate_scale,
    _sealed_lid_modes,
    _wood_axes,
)
from ..modal.shell import _shear_patch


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

class VolumeRadiator(NamedTuple):
    frequency_hz: float
    rt60_s: float
    pressure_per_n: float
    vent_time_s: float = 0.0
    puff_pa_per_n: float = 0.
    breath_band_hz: tuple[float, float] = (0., 0.)
    coherent_bandwidth_hz: float = math.inf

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
    if geom.shape != "closed_hollow_box":
        return 0.
    phi = _plate_phi(geom, np.asarray([point]), 1, 1)[0]
    mass = _lid_modal_mass(mat, geom)
    # Positive dynamic receptance at the pulse bandwidth (Laplace s=2pi/tau).
    hz, inertia = _sealed_lid_modes(mat, geom, mass)
    return float(phi**2 * np.sum(1/(inertia*((2*PI*hz)**2+(2*PI/tau)**2))))

def _volume_radiators(mat, geom, other, local_mass, bank, event_index, patch, other_mat=None):
    # Baffled surface pressure at 1 m is rho_air * dU/dt /(2*pi).
    # Drive each moving area through its own force-to-acceleration transfer.
    if geom.shape == "closed_hollow_box":
        ports = []
        pickup = bank.per_event_pickup_gains[event_index]
        area = _plate_area_mean(geom, 1, 1)*geom.area_m2
        # Project BOTH coupled lid-cavity eigenvectors onto the lid's volume velocity.
        for j, label in enumerate(bank.labels):
            if label in {"plate_11", "cavity"}:
                ports.append((j, area, max(geom.dims_m[:2])))
            elif label in {"plate_31", "plate_13"}:
                mean = _plate_area_mean(geom, int(label[-2]), int(label[-1]))
                ports.append((j, geom.area_m2*mean, max(geom.dims_m[:2])/3))
            elif label == "frame":
                rail_area = 2*bank.mass_kg[j]/(mat.density_kg_m3*geom.wall_thickness_m)
                ports.append((j, 2*rail_area/PI, max(geom.dims_m[2], rail_area/geom.dims_m[2])))
        # At each modal frequency the baffled volume source has radiation
        # resistance rho*(omega*A)^2/(2*pi*c). Cauchy-Schwarz bounds the
        # coherent pressure sum by the modes' combined dissipated power
        # when sum(R_rad / R_loss) <= 1, including coincident frame modes.
        resistance_ratio = 0.
        for j, area, _ in ports:
            omega = 2*PI*bank.frequency_hz[j]
            loss = 2*math.log(1000)*bank.mass_kg[j]/bank.rt60_s[j]
            resistance_ratio += RHO_AIR*(omega*area)**2/(2*PI*C_AIR*loss)
        scale = 1/math.sqrt(max(1., resistance_ratio))
        return [VolumeRadiator(bank.frequency_hz[j], bank.rt60_s[j],
                               RHO_AIR*(pickup[j]*area/bank.mass_kg[j])/(2*PI)*scale,
                               coherent_bandwidth_hz=min(3.5*bank.frequency_hz[j], C_AIR/(2*span)))
                for j, area, span in ports if pickup[j]*area != 0.]
    elif "pad_shear" in bank.labels:
        # Normal stress is reacted by the backing. Poisson expansion drives
        # shear at the exposed perimeter. Its projected area scales as h/r.
        j = bank.labels.index("pad_shear")
        depth, _, area = _shear_patch(geom, other)
        patch_share = min(1., patch/math.sqrt(area/PI))
        moving_area = (4/PI**2)*area*np.sinc(patch_share/2)**2
        aspect = depth/math.sqrt(area/PI)
        bulge = mat.poisson*aspect/math.hypot(1., aspect)
        pressure = RHO_AIR*moving_area*bulge/(2*PI*bank.mass_kg[j])
        freq = bank.frequency_hz[j]
        return [VolumeRadiator(freq, bank.rt60_s[j], pressure, coherent_bandwidth_hz=3.5*freq)]
    elif "compression" in bank.labels:
        # Air exits through the pores and the solid fraction sweeps the boundary
        # layer. On an impermeable support both contribute to normal volume flow.
        area = min(geom.area_m2, other.area_m2)
        # For a backed, linearly compressed layer the generalized frame
        # inertia is integral rho*(z/h)^2 dV. Pore volume exhaust is spread over
        # a through-depth transit of the drained frame.
        frame_mass = local_mass/3
        # Under the load the air must also escape radially. The area mean of
        # the squared distance to a disk's perimeter is R^2/6.
        path = math.sqrt(geom.dims_m[2]**2 + area/(6*PI))
        phi = mat.porosity_fibrous
        # Isotropic rigid-inclusion tortuosity estimate (1+phi)/(2*phi)
        # lengthens the open-pore path through the frame.
        fast_speed = mat.wave_speed_m_s*math.sqrt(2*phi/(1+phi)) if phi > 0.0 else 0.0
        slow_speed = fast_speed*math.sqrt(max(0.0, 1.0 - phi))
        if slow_speed > 0.0:
            vent_time = path/slow_speed
            # Fast and drained traversal rates bound the spectrum of exposed
            # pore jets. Loss at their geometric-mean frequency feeds the breath.
            band = (slow_speed/(2*PI*geom.dims_m[2]), fast_speed/(2*PI*geom.dims_m[2]))
            loss = mat.loss_factor_eta*(math.sqrt(band[0]*band[1])/250.)**mat.eta_freq_exp
        else:
            # Zero-frame-fraction limit (phi -> 1) or zero porosity: no drained pore-frame breath.
            vent_time = 0.0
            band = (0.0, 0.0)
            loss = 0.0
        pressure = RHO_AIR*area/(2*PI*frame_mass)
        if geom.is_static:
            # A backed layer shares normal displacement with the incident body's skin.
            load_mat = other_mat if other_mat is not None else _body_material(other)
            c_layer = geom.dims_m[2]*(1-mat.poisson**2)/mat.contact_modulus_pa
            c_load = 2*other.radius_m*(1-load_mat.poisson**2)/load_mat.contact_modulus_pa
            # Only the loaded footprint accelerates coherently at the contact
            # bandwidth. Refer the impactor's areal inertia to that footprint.
            area_fraction = min(1., PI*patch**2/area)
            driving_mass = frame_mass + other.mass_kg*area_fraction
            pressure *= frame_mass/driving_mass * c_layer/(c_layer+c_load)
        breath_p = pressure*(1-phi)*math.sqrt(phi*loss) if (slow_speed > 0.0 and phi < 1.0) else 0.0
        return [VolumeRadiator(bank.frequency_hz[0], bank.rt60_s[0], pressure, vent_time,
                               breath_p, band)]
    return []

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
