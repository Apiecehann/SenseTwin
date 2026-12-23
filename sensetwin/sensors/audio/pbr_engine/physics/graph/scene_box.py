"""Graph-native closed box: six supported panels and one lumped cavity."""
from __future__ import annotations

from dataclasses import replace
import math

from ...core.constants import RHO_AIR
from ...material.si.catalog import resolve_si_material
from ..modal.plate import _wood_axes
from ..sided_kernel import CAVITY
from .plate_profile import PlateProfile
from .scene_box_frame import with_frame3d
from .scene_frame import frame_element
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
    shear = _wood_axes(mat)[1].lt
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


def _point_port(index, point, footprints):
    radius = footprints[index] if index < len(footprints) else None
    return PortSpec(f"p{index}", "point", position=point,
                    footprint_radius_m=radius)


def panel_cells(spec, radii):
    """Match Hertz disk variance a²/5 along each axis of the contact."""
    if radii is None:
        return spec
    lid, *rest = spec.elements
    area, *points = lid.ports

    def cell(port, radius):
        if not radius:
            return port
        width = math.sqrt(12 / 5) * radius
        return replace(port, cell_m=(width, width))

    ports = (area, *map(cell, points, radii))
    return replace(spec, elements=(replace(lid, ports=ports), *rest))


def _panel(element_id: str, material: str, dims, thickness: float,
           area: float, max_modes: int, profile: PlateProfile,
           position, normal, boundary: str, points=(), point_footprints=(),
           modal_mass_kg: float | None = None) -> ElementSpec:
    """One panel with the box's own cavity behind it.

    A panel radiates into the room on its outer side only; the inner side is
    the enclosed air the fluid junction already carries as a compliance.
    ``position`` and ``normal`` put the panel on the box's own surface, so
    the microphone measures its retarded phase from where it is.
    """
    ports = [PortSpec("area", "area", area_m2=area)]
    ports.extend(
        _point_port(index, point, point_footprints)
        for index, point in enumerate(points)
    )
    return ElementSpec(
        element_id, "plate", material, dims,
        boundary=boundary, thickness_m=thickness,
        modal_mass_kg=modal_mass_kg, ports=tuple(ports),
        max_modes=max_modes, profile=profile, environment=CAVITY,
        face_position=position, face_normal=normal,
    )


def _panels(mat, dims, thickness: float, points, max_modes: int,
            boundary: str, point_footprints=(),
            modal_mass_kg: float | None = None):
    x, y, z = dims
    top = _panel_profile(mat, x, y, thickness)
    side_x = _panel_profile(mat, y, z, thickness)
    side_y = _panel_profile(mat, x, z, thickness)
    faces = (
        ("top", (x, y, thickness), x * y, top,
         (0.0, 0.0, z / 2.0), (0.0, 0.0, 1.0), points, point_footprints),
        ("bottom", (x, y, thickness), x * y, top,
         (0.0, 0.0, -z / 2.0), (0.0, 0.0, -1.0), (), ()),
        ("left", (y, z, thickness), y * z, side_x,
         (-x / 2.0, 0.0, 0.0), (-1.0, 0.0, 0.0), (), ()),
        ("right", (y, z, thickness), y * z, side_x,
         (x / 2.0, 0.0, 0.0), (1.0, 0.0, 0.0), (), ()),
        ("front", (x, z, thickness), x * z, side_y,
         (0.0, -y / 2.0, 0.0), (0.0, -1.0, 0.0), (), ()),
        ("back", (x, z, thickness), x * z, side_y,
         (0.0, y / 2.0, 0.0), (0.0, 1.0, 0.0), (), ()),
    )
    return tuple(
        _panel(element_id, mat.name, dims_m, thickness, area, max_modes,
               profile, position, normal, boundary, ports, footprints,
               modal_mass_kg=modal_mass_kg)
        for (element_id, dims_m, area, profile, position, normal,
             ports, footprints) in faces
    )


def _with_planar_frame(panels, material, dims, thickness, area):
    """Opt the top panel into one rigid planar rim, leaving others whole."""
    frame = frame_element(
        material, dims[0], dims[1], thickness,
        section_area_m2=area,
    )
    top, *others = panels
    top = replace(
        top, rigid_body=True, frame_boundary=True,
        ports=top.ports + frame.ports,
    )
    joints = tuple(
        JunctionSpec(f"frame_{port.id}", "glue",
                     (f"top.{port.id}", f"frame.{port.id}"))
        for port in frame.ports
    )
    return (top, *others, frame), joints


def _frame_option(panels, material, dims, thickness, area):
    """Validate the opt-in section area and add its planar assembly."""
    if area is None:
        return panels, ()
    if not math.isfinite(area) or area <= 0.0:
        raise ValueError("frame_section_area_m2 must be positive and finite")
    return _with_planar_frame(panels, material, dims, thickness, area)


def _valid_frame_section(section) -> bool:
    return len(section) == 2 and all(
        math.isfinite(value) and value > 0.0 for value in section)


def _no_frame3d(panels, elastic):
    if elastic:
        raise ValueError("elastic_frame needs frame3d_section_m")
    return panels, ()


def _validate_frame3d_request(section, planar_area) -> None:
    if planar_area is not None:
        raise ValueError("Planar and three-dimensional frames are exclusive")
    if not _valid_frame_section(section):
        raise ValueError("frame3d_section_m needs two positive finite lengths")


def _frame3d_option(panels, material, dims, section, elastic, planar_area):
    """Validate the section and add the closed frame."""
    if section is None:
        return _no_frame3d(panels, elastic)
    _validate_frame3d_request(section, planar_area)
    return with_frame3d(panels, material, dims, section, elastic)


_PANEL_BOUNDARIES = frozenset({"simply_supported", "clamped"})


def box_scene(material: str = "hardwood",
              dims_m: tuple[float, float, float] = (0.30, 0.20, 0.15),
              thickness_m: float = 0.004,
              points: tuple[tuple[float, float, float], ...] = (
                  (0.0, 0.0, 0.0),
              ),
              max_modes: int | None = None,
              cavity_damping_ns_m: float = 0.0,
              panel_mass_kg: float | None = None,
              panel_boundary: str = "simply_supported",
              point_footprints_m: tuple[float, ...] = (),
              frame_section_area_m2: float | None = None,
              frame3d_section_m: tuple[float, float] | None = None,
              elastic_frame: bool = False) -> AssemblySpec:
    """A sealed rectangular box: six supported panels, one cavity.

    Each panel uses a plate profile with an edge and seam loss, so the
    assembly does not ring like a free plate. The panel edges are held by
    the rigid frame implied by the plate basis, and the panel states the
    box's own cavity behind it. The cavity is a lumped compliance and
    inertance between the signed panel area motions; it models the lowest
    cavity mode, not higher axial or three-dimensional cavity modes.

    ``points`` are top-panel contact points in the panel's local (x, y)
    coordinates. ``panel_mass_kg`` is the first bending modal mass of the
    panel stock, in kg, when a scene states one; all six panels are cut
    from that stock. ``panel_boundary`` says how the frame holds each
    panel's edge: supported, or clamped when the box states that its stock
    is pressed into the frame rather than resting on it. A part that can
    detach is a different object and therefore a different assembly; this
    template describes only permanently joined panels.

    ``frame_section_area_m2`` opts the top panel into a planar rigid rim.
    It is unset by default, which preserves the six-panel bank and canaries.
    ``frame3d_section_m`` instead binds all six panels to a rectangular cage;
    ``elastic_frame`` selects its twelve axial/bending/torsional rails rather
    than the six-rigid-coordinate cage. The two frame options are exclusive.
    """
    if panel_boundary not in _PANEL_BOUNDARIES:
        raise ValueError(
            f"box panel boundary {panel_boundary!r} is not supported")
    if point_footprints_m and len(point_footprints_m) != len(points):
        raise ValueError("Box point footprints must match the contact points")
    mat = resolve_si_material(material)
    inner = _inner_dims(dims_m, thickness_m)
    volume = inner[0] * inner[1] * inner[2]
    panels = _panels(
        mat, dims_m, thickness_m, points, max_modes, panel_boundary,
        point_footprints_m, panel_mass_kg)
    panels, frame_junctions = _frame_option(
        panels, material, dims_m, thickness_m, frame_section_area_m2)
    panels, cage_junctions = _frame3d_option(
        panels, material, dims_m, frame3d_section_m, elastic_frame,
        frame_section_area_m2)
    junctions = list(frame_junctions + cage_junctions)
    ports = tuple(f"{element.id}.area" for element in panels[:6])
    junctions.append(JunctionSpec(
        "cavity", "fluid", ports, volume_m3=volume,
        damping_ns_m=cavity_damping_ns_m,
        inertance_kg_m4=_cavity_inertance(volume, inner),
    ))
    contact_ports = tuple(
        f"top.p{index}" for index in range(len(points))
    )
    return AssemblySpec(
        panels, tuple(junctions), contact_ports=contact_ports,
        support_ports=contact_ports, name="closed_box",
    )
