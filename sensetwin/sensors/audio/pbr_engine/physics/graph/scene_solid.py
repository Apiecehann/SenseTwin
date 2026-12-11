"""Solid scenes: a rectangular block and a sphere.

Each template states the family's point drive beside its modes: the block's
Weyl taper and transit band, the sphere's ``1/order`` weight, and the local
mass the drive is referred to. The element applies the profile, so an
assembled bank's pressure is the body resonator's for the same mode.

A block whose description says its face indents the surface it rests on
states that support: four foot points at its footprint corners, each bound
to the rigid ground by the Hertz profile its own weight pre-loads. The
block's heave and two rocks then enter the mode set; the family's
calibration prices them. A block that is only a member of a group keeps its
support for the group's contacts to state, not for itself.
"""
from __future__ import annotations

import math

from ...core.constants import STANDARD_GRAVITY
from ...material.si.catalog import resolve_si_material
from ..contact import support_compliance
from .contact_profile import ContactProfile
from .drive_calibration import transit_corner_hz
from .drive_profile import DriveProfile
from .spec import AssemblySpec, ElementSpec, JunctionSpec, PortSpec

_BLOCK_TAPER_LABEL = "weyl"
_BLOCK_TAPER_HZ = 5800.0
_FOOT_CORNERS = ((-1.0, -1.0), (-1.0, 1.0), (1.0, -1.0), (1.0, 1.0))


def _point_ports(points):
    return tuple(
        PortSpec(f"p{index}", "point", position=point)
        for index, point in enumerate(points)
    )


def _local_mass(local_mass_kg: float | None, mass: float) -> float:
    return mass if local_mass_kg is None else local_mass_kg


def _foot_radius(mat, dims) -> float:
    """The corner curvature the block's asperities present."""
    return math.sqrt(min(dims[0], dims[1]) * mat.surface_roughness_m)


def _foot_ports(dims, radius: float):
    """One foot point at each corner of the block's footprint."""
    x, y, z = dims
    return tuple(
        PortSpec(f"foot{index}", "point",
                 position=(sx * x / 2.0, sy * y / 2.0, -z / 2.0),
                 radius_m=radius, footing=True)
        for index, (sx, sy) in enumerate(_FOOT_CORNERS)
    )


def _foot_junctions(radius: float, modulus_pa: float, load_n: float):
    """The four supports, each linearized at its quarter of the weight."""
    return tuple(
        JunctionSpec(f"foot{index}", "support", (f"block.foot{index}",),
                     contact_profile=ContactProfile(
                         load_n, radius, effective_modulus_pa=modulus_pa),
                     damping_ns_m=0.0)
        for index in range(len(_FOOT_CORNERS))
    )


def _resting_support(mat, dims, table_material: str, load_n: float):
    """The foot radius, the pair modulus and the four support junctions."""
    radius = _foot_radius(mat, dims)
    bench = resolve_si_material(table_material) if table_material else None
    modulus = 1.0 / support_compliance(mat, True, bench)
    return radius, modulus, _foot_junctions(radius, modulus, load_n)


def solid_block_scene(material: str = "hardwood",
                      dims_m: tuple[float, float, float] = (
                          0.30, 0.20, 0.15),
                      points: tuple[tuple[float, float, float], ...] = (
                          (0.0, 0.0, 0.0),
                      ),
                      max_modes: int = 42,
                      local_mass_kg: float | None = None,
                      resting: bool = False,
                      table_material: str = "",
                      body_mass_kg: float | None = None,
                      grain_axis: int | None = None) -> AssemblySpec:
    """A rectangular solid block driven at one or more face points."""
    mat = resolve_si_material(material)
    mass = math.prod(dims_m) * mat.density_kg_m3
    ports = _point_ports(points)
    drive = DriveProfile(
        local_mass_kg=_local_mass(local_mass_kg, mass),

        weight_rule="block",
        taper_label=_BLOCK_TAPER_LABEL,
        taper_hz=_BLOCK_TAPER_HZ,
        transit_corner_hz=transit_corner_hz(mat, dims_m),
    )
    junctions = ()
    if resting:
        weight = mass if body_mass_kg is None else body_mass_kg
        radius, _, junctions = _resting_support(
            mat, dims_m, table_material, weight * STANDARD_GRAVITY / 4.0)
        ports += _foot_ports(dims_m, radius)
    element = ElementSpec(
        "block", "solid", material, dims_m, boundary="free",
        ports=ports, max_modes=max_modes, solid_basis="block",
        grain_axis=grain_axis,
        drive=drive, rigid_body=resting,
        rigid_mass_kg=(mass if body_mass_kg is None else body_mass_kg)
        if resting else None,
    )
    contact_ports = tuple(
        f"block.p{index}" for index in range(len(points))
    )
    feet = tuple(
        f"block.foot{index}" for index in range(len(_FOOT_CORNERS))
    )
    return AssemblySpec(
        (element,), junctions, contact_ports=contact_ports,
        support_ports=contact_ports + (feet if resting else ()),
        name="solid_block",
    )


def solid_sphere_scene(material: str = "hardwood",
                       radius_m: float = 0.08,
                       points: tuple[tuple[float, float, float], ...] = (
                           (0.0, 0.0, 0.0),
                       ),
                       max_modes: int = 4,
                       local_mass_kg: float | None = None) -> AssemblySpec:
    """A solid sphere as one spheroidal family."""
    mat = resolve_si_material(material)
    mass = mat.density_kg_m3 * 4.0 * math.pi * radius_m ** 3 / 3.0
    ports = _point_ports(points)
    drive = DriveProfile(
        local_mass_kg=_local_mass(local_mass_kg, mass),

        weight_rule="order",
    )
    element = ElementSpec(
        "sphere", "solid", material,
        (radius_m, radius_m, radius_m), boundary="free",
        ports=ports, max_modes=max_modes, solid_basis="sphere",
        drive=drive,
    )
    contact_ports = tuple(
        f"sphere.p{index}" for index in range(len(points))
    )
    return AssemblySpec(
        (element,), (), contact_ports=contact_ports,
        support_ports=contact_ports,
        name="solid_sphere",
    )