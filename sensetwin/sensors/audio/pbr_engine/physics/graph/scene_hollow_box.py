"""Graph-native closed hollow box: lid, cavity, panels and frame beams."""
from __future__ import annotations

from dataclasses import replace

from ...material.si.catalog import resolve_si_material
from ..bodies import BodyGeometrySpec
from ..modal.plate import _lid_modal_mass
from .scene_box import box_scene
from .spec import AssemblySpec, ElementSpec, JunctionSpec, PortSpec


def _lid_modal_mass_for(mat, dims, thickness: float) -> float:
    x, y, z = dims
    body_mass = mat.density_kg_m3 * x * y * z
    geometry = BodyGeometrySpec(
        mat.name, "closed_hollow_box", body_mass, (x, y, z),
        thickness, "edge_clamped",
    )
    return _lid_modal_mass(mat, geometry)


def hollow_box_scene(material: str = "hardwood",
                     dims_m: tuple[float, float, float] = (
                         0.30, 0.20, 0.15),
                     thickness_m: float = 0.004,
                     points: tuple[tuple[float, float, float], ...] = (
                         (0.0, 0.0, 0.0),
                     ),
                     max_modes: int = 6) -> AssemblySpec:
    """A closed box with a sealed lid, five panels and two frame beams.

    The six panels reuse ``box_scene``'s edge/seam calibration. The top
    panel becomes a clamped lid over one ``air_volume``; the cavity is
    glued to the lid's area mean, not to every panel. Two clamped-clamped
    beams carry the perimeter frame families.

    The frame beams are structural coordinates of the same object. They
    are not coupled to the panels by an additional spring; the template
    does not claim panel-frame transmission.
    """
    base = box_scene(
        material, dims_m, thickness_m, points, max_modes
    )
    mat = resolve_si_material(material)
    x, y, z = dims_m
    panel = _lid_modal_mass_for(mat, dims_m, thickness_m)
    lid = replace(
        next(element for element in base.elements if element.id == "top"),
        id="lid", boundary="clamped", modal_mass_kg=panel, max_modes=1,
    )
    cavity = ElementSpec(
        "cavity", "air_volume", mat.name, (x, y, z),
        ports=(PortSpec("piston", "area"),), max_modes=2,
    )
    frame_x = ElementSpec(
        "frame_x", "beam", mat.name, (x, z, thickness_m),
        boundary="clamped", beam_basis="bending", max_modes=1,
    )
    frame_y = ElementSpec(
        "frame_y", "beam", mat.name, (y, z, thickness_m),
        boundary="clamped", beam_basis="bending", max_modes=1,
    )
    elements = tuple(
        lid if element.id == "top" else element
        for element in base.elements
    ) + (cavity, frame_x, frame_y)
    glue = JunctionSpec(
        "lid_cavity", "glue", ("lid.area", "cavity.piston")
    )
    contact_ports = tuple(
        ref.replace("top.", "lid.") for ref in base.contact_ports
    )
    return AssemblySpec(
        elements, (glue,), contact_ports=contact_ports,
        name="closed_hollow_box",
    )
