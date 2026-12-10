"""Solid scenes: a rectangular block and a sphere.

Each template states the family's point drive beside its modes: the block's
Weyl taper and transit band, the sphere's ``1/order`` weight, and the local
mass the drive is referred to. The element applies the profile, so an
assembled bank's pressure is the body resonator's for the same mode.
"""
from __future__ import annotations

import math

from ...material.si.catalog import resolve_si_material
from .drive_calibration import transit_corner_hz
from .drive_profile import DriveProfile
from .spec import AssemblySpec, ElementSpec, PortSpec

_BLOCK_TAPER_LABEL = "weyl"
_BLOCK_TAPER_HZ = 5800.0


def _point_ports(points):
    return tuple(
        PortSpec(f"p{index}", "point", position=point)
        for index, point in enumerate(points)
    )


def _local_mass(local_mass_kg: float | None, mass: float) -> float:
    return mass if local_mass_kg is None else local_mass_kg


def solid_block_scene(material: str = "hardwood",
                      dims_m: tuple[float, float, float] = (
                          0.30, 0.20, 0.15),
                      points: tuple[tuple[float, float, float], ...] = (
                          (0.0, 0.0, 0.0),
                      ),
                      max_modes: int = 42,
                      local_mass_kg: float | None = None) -> AssemblySpec:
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
    element = ElementSpec(
        "block", "solid", material, dims_m, boundary="free",
        ports=ports, max_modes=max_modes, solid_basis="block",
        drive=drive,
    )
    contact_ports = tuple(
        f"block.p{index}" for index in range(len(points))
    )
    return AssemblySpec(
        (element,), (), contact_ports=contact_ports,
        support_ports=contact_ports, name="solid_block",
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
