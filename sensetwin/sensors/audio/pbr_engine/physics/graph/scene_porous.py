"""Porous pad scenes: unloaded and loaded fibrous layers."""
from __future__ import annotations

from ...core.constants import PI
from ...material.si.catalog import resolve_si_material
from .layer_profile import LayerProfile
from .spec import AssemblySpec, ElementSpec, PortSpec


def porous_pad_scene(material: str = "open_cell_foam",
                     dims_m: tuple[float, float, float] = (
                         0.20, 0.20, 0.02),
                     points: tuple[tuple[float, float, float], ...] = (
                         (0.0, 0.0, 0.0),
                     ),
                     max_modes: int | None = None) -> AssemblySpec:
    """A drained-frame pad whose base rests on a rigid substrate."""
    ports = tuple(
        PortSpec(f"p{index}", "point", position=point)
        for index, point in enumerate(points)
    )
    element = ElementSpec(
        "pad", "porous", material, dims_m,
        boundary="rigid", ports=ports, max_modes=max_modes,
    )
    contact_ports = tuple(
        f"pad.p{index}" for index in range(len(points))
    )
    return AssemblySpec(
        (element,), (), contact_ports=contact_ports,
        support_ports=contact_ports, name="porous_pad",
    )


def loaded_porous_scene(material: str = "open_cell_foam",
                        dims_m: tuple[float, float, float] = (
                            0.20, 0.20, 0.02),
                        thickness_m: float | None = None,
                        load_material: str = "hardwood",
                        load_radius_m: float = 0.05,
                        load_mass_kg: float = 1.0,
                        load_depth_m: float | None = None,
                        points: tuple[tuple[float, float, float], ...] = (
                            (0.0, 0.0, 0.0),
                        ),
                        max_modes: int | None = None) -> AssemblySpec:
    """A fibrous layer compressed by a body of the given footprint."""
    mat = resolve_si_material(material)
    load = resolve_si_material(load_material)
    thickness = thickness_m or dims_m[2]
    load_depth = load_depth_m or 2.0 * load_radius_m
    load_area = min(dims_m[0] * dims_m[1], PI * load_radius_m ** 2)
    pad_mass = mat.density_kg_m3 * dims_m[0] * dims_m[1] * thickness
    local_mass = min(
        pad_mass, mat.density_kg_m3 * load_area * thickness
    )
    profile = LayerProfile(
        load_radius_m=load_radius_m,
        load_depth_m=load_depth,
        load_mass_kg=load_mass_kg,
        load_modulus_pa=load.contact_modulus_pa,
        load_poisson=load.poisson,
        local_mass_kg=local_mass,
        velocity_fraction=1.0,
    )
    ports = tuple(
        PortSpec(f"p{index}", "point", position=point)
        for index, point in enumerate(points)
    )
    element = ElementSpec(
        "pad", "layer", material, dims_m, boundary="rigid",
        thickness_m=thickness, ports=ports, max_modes=max_modes,
        profile=profile, layer_basis="compression",
    )
    contact_ports = tuple(
        f"pad.p{index}" for index in range(len(points))
    )
    return AssemblySpec(
        (element,), (), contact_ports=contact_ports,
        support_ports=contact_ports,
        name="loaded_porous",
    )
