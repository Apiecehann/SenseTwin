"""Graph-native closed box: six supported panels and one lumped cavity."""
from __future__ import annotations

import math

from ...core.constants import RHO_AIR
from ...material.si.catalog import resolve_si_material
from ..modal.plate import _wood_axes
from ..sided_kernel import CAVITY
from .plate_profile import PlateProfile
from .spec import AssemblySpec, ElementSpec, JunctionSpec, PortSpec


def _inner_dims(dims, thickness: float):
    inner = tuple(length - 2.0 * thickness for length in dims)
    if any(length <= 0.0 for length in inner):
        raise ValueError("Box walls leave no inner cavity")
    return inner


def _cavity_inertance(volume: float, inner) -> float:
    # The first cavity mode runs along the shortest inner dimension.
    area = volume / min(inner)
    return RHO_AIR * volume / (3.0 * area * area)


def _seam_loss(mat, span_a: float, span_b: float,
               thickness: float) -> float:
    share = min(1.0, 2.0 * thickness * (1.0 / span_a + 1.0 / span_b))
    shear = _wood_axes(mat)[1][-1]
    return 2.0 * share * math.sqrt(2.0 * mat.loss_factor_eta / shear)


def _panel_profile(mat, span_a: float, span_b: float,
                   thickness: float) -> PlateProfile:
    return PlateProfile(
        boundary_eta=0.004 + _seam_loss(mat, span_a, span_b, thickness),
        damping_scale=1.0,
        legacy_weights=False,
        corner_rolloff=False,
        port_factor=1.0,
        physical_ports=True,
    )


def _panel(element_id: str, material: str, dims, thickness: float,
           area: float, max_modes: int, profile: PlateProfile,
           points=(), modal_mass_kg: float | None = None) -> ElementSpec:
    """One panel with the box's own cavity behind it.

    A panel radiates into the room on its outer side only; the inner side is
    the enclosed air the fluid junction already carries as a compliance.
    """
    ports = [PortSpec("area", "area", area_m2=area)]
    ports.extend(
        PortSpec(f"p{index}", "point", position=point)
        for index, point in enumerate(points)
    )
    return ElementSpec(
        element_id, "plate", material, dims,
        boundary="simply_supported", thickness_m=thickness,
        modal_mass_kg=modal_mass_kg, ports=tuple(ports),
        max_modes=max_modes, profile=profile, environment=CAVITY,
    )


def _panels(mat, dims, thickness: float, points, max_modes: int,
            modal_mass_kg: float | None = None):
    x, y, z = dims
    top = _panel_profile(mat, x, y, thickness)
    side_x = _panel_profile(mat, y, z, thickness)
    side_y = _panel_profile(mat, x, z, thickness)
    return (
        _panel("top", mat.name, (x, y, thickness), thickness,
               x * y, max_modes, top, points, modal_mass_kg),
        _panel("bottom", mat.name, (x, y, thickness), thickness,
               x * y, max_modes, top, modal_mass_kg=modal_mass_kg),
        _panel("left", mat.name, (y, z, thickness), thickness,
               y * z, max_modes, side_x, modal_mass_kg=modal_mass_kg),
        _panel("right", mat.name, (y, z, thickness), thickness,
               y * z, max_modes, side_x, modal_mass_kg=modal_mass_kg),
        _panel("front", mat.name, (x, z, thickness), thickness,
               x * z, max_modes, side_y, modal_mass_kg=modal_mass_kg),
        _panel("back", mat.name, (x, z, thickness), thickness,
               x * z, max_modes, side_y, modal_mass_kg=modal_mass_kg),
    )


def box_scene(material: str = "hardwood",
              dims_m: tuple[float, float, float] = (0.30, 0.20, 0.15),
              thickness_m: float = 0.004,
              points: tuple[tuple[float, float, float], ...] = (
                  (0.0, 0.0, 0.0),
              ),
              max_modes: int = 6,
              cavity_damping_ns_m: float = 0.0,
              panel_mass_kg: float | None = None) -> AssemblySpec:
    """A sealed rectangular box: six supported panels, one cavity.

    Each panel uses a plate profile with an edge and seam loss, so the
    assembly does not ring like a free plate. The panel edges are held by
    the rigid frame implied by the simply supported plate basis, and the
    panel states the box's own cavity behind it. The cavity is a lumped
    compliance and inertance between the signed panel area motions; it
    models the lowest cavity mode, not higher axial or three-dimensional
    cavity modes.

    ``points`` are top-panel contact points in the panel's local (x, y)
    coordinates. ``panel_mass_kg`` is the first bending modal mass of the
    panel stock, in kg, when a scene states one; all six panels are cut
    from that stock. A part that can detach is a different object and
    therefore a different assembly; this template describes only
    permanently joined panels.
    """
    mat = resolve_si_material(material)
    inner = _inner_dims(dims_m, thickness_m)
    volume = inner[0] * inner[1] * inner[2]
    panels = _panels(
        mat, dims_m, thickness_m, points, max_modes, panel_mass_kg)
    ports = tuple(f"{element.id}.area" for element in panels)
    junction = JunctionSpec(
        "cavity", "fluid", ports, volume_m3=volume,
        damping_ns_m=cavity_damping_ns_m,
        inertance_kg_m4=_cavity_inertance(volume, inner),
    )
    contact_ports = tuple(
        f"top.p{index}" for index in range(len(points))
    )
    return AssemblySpec(
        panels, (junction,), contact_ports=contact_ports, name="closed_box"
    )
