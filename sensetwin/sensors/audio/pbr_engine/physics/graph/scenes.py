"""Scene templates: graph definitions calibrated to a physical object.

The framework never imports this module. A scene template chooses generic
elements, ports and calibration values; it is the layer that owns legacy
shape names and their numeric conventions.
"""
from __future__ import annotations

import math
from typing import NamedTuple

from ...material.si.catalog import resolve_si_material
from ...material.si.prior import SIMaterialPrior
from .plate_profile import PlateProfile
from .spec import AssemblySpec, ElementSpec, JunctionSpec, PortSpec


class _PlateSupport(NamedTuple):
    """How a body boundary holds a plate: its edge and the foot loss."""

    edge: str
    loss: str


_PLATE_SUPPORT = {
    "free": _PlateSupport("free", "none"),
    "nested_in_vessel": _PlateSupport("free", "none"),
    "table_resting": _PlateSupport("free", "resting"),
    "edge_clamped": _PlateSupport("clamped", "resting"),
    "fixed_static": _PlateSupport("clamped", "gauge"),
    "wire_rack": _PlateSupport("free", "gauge"),
    "rail_supported": _PlateSupport("free", "gauge"),
}


def _plate_support(support: str) -> _PlateSupport:
    """The edge and foot loss a body boundary means to a plate.

    The legacy loss stage is the source: a resting or clamped foot adds the
    material loss, a gauge-held boundary adds the thickness share, and a free
    or nested boundary adds nothing. The edge follows the legacy clamp test,
    which holds only a fixed or clamped boundary to a clamped edge.
    """
    try:
        return _PLATE_SUPPORT[support]
    except KeyError:
        raise ValueError(
            f"flat_plate support {support!r} is not supported"
        ) from None


def _plate_boundary_eta(mat, dims, thickness: float, loss: str) -> float:
    if loss == "resting":
        return mat.loss_factor_eta + 0.004
    if loss == "gauge":
        return min(0.15, thickness / max(dims[0], dims[1]))
    return 0.0


def flat_plate_scene(material: str | SIMaterialPrior = "hardwood",
                     dims_m: tuple[float, float, float] = (0.4, 0.2, 0.002),
                     thickness_m: float | None = None,
                     support: str = "free",
                     points: tuple[tuple[float, float, float], ...] = (
                         (0.0, 0.0, 0.0),
                     ),
                     resolved_contact: bool = False,
                     structural_damping_scale: float = 1.0,
                     max_modes: int | None = None) -> AssemblySpec:
    """A legacy-compatible flat plate built from one generic plate node."""
    mat = resolve_si_material(material)
    thickness = thickness_m or dims_m[2]
    body_mass = mat.density_kg_m3 * dims_m[0] * dims_m[1] * thickness
    support_rule = _plate_support(support)
    boundary_eta = _plate_boundary_eta(
        mat, dims_m, thickness, support_rule.loss)
    scale = 1.0 if support == "free" else structural_damping_scale
    profile = PlateProfile(
        boundary_eta=boundary_eta,
        damping_scale=scale,
        local_mass_kg=body_mass,
        resolved_contact=resolved_contact,
        legacy_weights=True,
        corner_rolloff=True,
        port_factor=0.5,
    )
    ports = tuple(
        PortSpec(f"p{index}", "point", position=point)
        for index, point in enumerate(points)
    )
    element = ElementSpec(
        "plate", "plate", material, dims_m, boundary=support_rule.edge,
        thickness_m=thickness, ports=ports, max_modes=max_modes,
        profile=profile,
    )
    contact_ports = tuple(f"plate.{port.id}" for port in ports)
    return AssemblySpec(
        (element,), (), contact_ports=contact_ports,
        support_ports=contact_ports, name="flat_plate",
    )


def _table_profile(mat, dims, thickness: float, support: str,
                   structural_damping_scale: float,
                   body_mass: float,
                   isotropic_basis: bool = True) -> PlateProfile:
    support_rule = _plate_support(support)
    boundary_eta = _plate_boundary_eta(mat, dims, thickness, support_rule.loss)
    scale = 1.0 if support == "free" else structural_damping_scale
    return PlateProfile(
        boundary_eta=boundary_eta,
        damping_scale=scale,
        local_mass_kg=body_mass,
        legacy_weights=False,
        corner_rolloff=False,
        port_factor=0.5,
        isotropic_basis=isotropic_basis,
        flat_pickup=True,
    )


def _validate_legs(leg_dims, damping_ratio: float) -> None:
    if len(leg_dims) != 3 or any(value <= 0.0 for value in leg_dims):
        raise ValueError("A table leg needs three positive dimensions")
    if not 0.0 <= damping_ratio < 1.0:
        raise ValueError("Table leg damping ratio must be in [0, 1)")


def _leg_junctions(supports, material: str, body_mass: float,
                   leg_dims, damping_ratio: float):
    if not supports:
        return (), ()
    _validate_legs(leg_dims, damping_ratio)
    mat = resolve_si_material(material)
    area = leg_dims[0] * leg_dims[1]
    stiffness = mat.youngs_pa * area / leg_dims[2]
    mass_each = body_mass / len(supports)
    damping = 2.0 * damping_ratio * math.sqrt(stiffness * mass_each)
    ports = tuple(
        PortSpec(f"s{index}", "point", position=point)
        for index, point in enumerate(supports)
    )
    junctions = tuple(
        JunctionSpec(
            f"leg{index}", "support", (f"plate.s{index}",),
            stiffness_n_m=stiffness, damping_ns_m=damping,
        )
        for index in range(len(supports))
    )
    return ports, junctions


def flat_table_scene(material: str | SIMaterialPrior = "hardwood",
                     dims_m: tuple[float, float, float] = (
                         0.6, 0.4, 0.005),
                     thickness_m: float | None = None,
                     support: str = "table_resting",
                     points: tuple[tuple[float, float, float], ...] = (
                         (0.0, 0.0, 0.0),
                     ),
                     supports: tuple[tuple[float, float, float], ...] = (),
                     leg_material: str = "hardwood",
                     leg_dims_m: tuple[float, float, float] = (
                         0.04, 0.04, 0.7),
                     support_damping_ratio: float = 0.02,
                     structural_damping_scale: float = 1.0,
                     isotropic_basis: bool = True,
                     clamped: bool = False,
                     max_modes: int | None = None) -> AssemblySpec:
    """A tabletop with optional compliant legs on a rigid floor.

    With no ``supports`` the scene reproduces the legacy flat-table plate.
    Each supplied support point becomes a finite-stiffness ``support``
    junction whose axial stiffness comes from the leg section and length.
    Support points belong inside the plate edge: the legacy plate basis is
    zero on the edge, so an edge support would carry no modal motion.

    ``isotropic_basis`` and ``clamped`` reproduce the legacy table's two
    plate variants: an isotropic top that is never edge-clamped, and an
    orthotropic top that clamps a fixed or clamped boundary.
    """
    mat = resolve_si_material(material)
    thickness = thickness_m or dims_m[2]
    body_mass = mat.density_kg_m3 * dims_m[0] * dims_m[1] * thickness
    profile = _table_profile(
        mat, dims_m, thickness, support, structural_damping_scale,
        body_mass, isotropic_basis,
    )
    point_ports = tuple(
        PortSpec(f"p{index}", "point", position=point)
        for index, point in enumerate(points)
    )
    leg_ports, junctions = _leg_junctions(
        supports, leg_material, body_mass, leg_dims_m,
        support_damping_ratio,
    )
    element = ElementSpec(
        "plate", "plate", material, dims_m,
        boundary="clamped" if clamped else "free",
        thickness_m=thickness, ports=point_ports + leg_ports,
        max_modes=max_modes, profile=profile,
    )
    contact_ports = tuple(
        f"plate.p{index}" for index in range(len(point_ports))
    )
    return AssemblySpec(
        (element,), junctions, contact_ports=contact_ports,
        support_ports=contact_ports,
        name="flat_table",
    )
