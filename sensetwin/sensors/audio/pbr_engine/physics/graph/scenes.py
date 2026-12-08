"""Scene templates: graph definitions calibrated to a physical object.

The framework never imports this module. A scene template chooses generic
elements, ports and calibration values; it is the layer that owns legacy
shape names and their numeric conventions.
"""
from __future__ import annotations

from ...material.si.catalog import resolve_si_material
from .plate_profile import PlateProfile
from .spec import AssemblySpec, ElementSpec, PortSpec


def _plate_edge(support: str) -> str:
    if support in {"fixed_static", "edge_clamped"}:
        return "clamped"
    if support in {"free", "table_resting"}:
        return "free"
    raise ValueError(f"flat_plate support {support!r} is not supported")


def _plate_boundary_eta(mat, dims, thickness: float,
                        support: str) -> float:
    if support == "free":
        return 0.0
    if support in {"table_resting", "edge_clamped"}:
        return mat.loss_factor_eta + 0.004
    if support == "fixed_static":
        return min(0.15, thickness / max(dims[0], dims[1]))
    raise ValueError(f"flat_plate support {support!r} is not supported")


def flat_plate_scene(material: str = "hardwood",
                     dims_m: tuple[float, float, float] = (0.4, 0.2, 0.002),
                     thickness_m: float | None = None,
                     support: str = "free",
                     points: tuple[tuple[float, float, float], ...] = (
                         (0.0, 0.0, 0.0),
                     ),
                     resolved_contact: bool = False,
                     structural_damping_scale: float = 1.0,
                     max_modes: int = 12) -> AssemblySpec:
    """A legacy-compatible flat plate built from one generic plate node."""
    mat = resolve_si_material(material)
    thickness = thickness_m or dims_m[2]
    body_mass = mat.density_kg_m3 * dims_m[0] * dims_m[1] * thickness
    edge = _plate_edge(support)
    boundary_eta = _plate_boundary_eta(mat, dims_m, thickness, support)
    scale = 1.0 if support == "free" else structural_damping_scale
    profile = PlateProfile(
        boundary_eta=boundary_eta,
        damping_scale=scale,
        velocity_fraction=1.0 - mat.porosity_fibrous,
        local_mass_kg=body_mass,
        resolved_contact=resolved_contact,
        legacy_weights=True,
        corner_rolloff=True,
        pressure_norm=True,
        port_factor=0.5,
    )
    ports = tuple(
        PortSpec(f"p{index}", "point", position=point)
        for index, point in enumerate(points)
    )
    element = ElementSpec(
        "plate", "plate", material, dims_m, boundary=edge,
        thickness_m=thickness, ports=ports, max_modes=max_modes,
        profile=profile,
    )
    contact_ports = tuple(f"plate.{port.id}" for port in ports)
    return AssemblySpec(
        (element,), (), contact_ports=contact_ports, name="flat_plate"
    )
