"""What each scene rule passes to its template.

A builder reads a body description and calls one scene template. It carries
no physics of its own: the template owns the calibration, and this layer only
decides which of the description's fields are the template's arguments. A
legacy ``shape`` name stops here.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

from .scene_bowl import bowl_scene
from .scene_box import box_scene, panel_cells
from .scene_layer import backed_rubber_scene
from .scene_porous import loaded_porous_scene, porous_pad_scene
from .scene_rail import rail_scene
from .scene_rod import solid_cylinder_scene, wire_rack_scene
from .scene_solid import solid_block_scene, solid_sphere_scene
from .scene_tread import stair_tread_scene
from .scene_vessel import vessel_scene
from .scene_wall import wall_scene
from .scenes import flat_plate_scene, flat_table_scene
from .spec import AssemblySpec

if TYPE_CHECKING:
    from .body_scene import BodyContext

_RAIL_RADIUS_M = 0.005


def _thickness(geom) -> float:
    """The gauge a shell or plate description carries."""
    return geom.wall_thickness_m or geom.dims_m[2]


def _load_parts(context: BodyContext):
    """The pressing body's geometry and material."""
    return context.contact_load


def build_plate(context: BodyContext) -> AssemblySpec:
    return flat_plate_scene(
        material=context.mat,
        dims_m=context.geom.dims_m,
        thickness_m=_thickness(context.geom),
        support=context.geom.support_boundary,
        points=context.points,
        resolved_contact=context.resolved_contact,
        structural_damping_scale=context.structural_damping_scale,
    )


def build_table(context: BodyContext) -> AssemblySpec:
    """The tabletop family's parity reference: one calibrated plate."""
    orthotropic = context.geom.shape == "orthotropic_plate"
    clamped = (orthotropic
               and context.geom.support_boundary in {"fixed_static",
                                                     "edge_clamped"})
    return flat_table_scene(
        material=context.mat,
        dims_m=context.geom.dims_m,
        thickness_m=_thickness(context.geom),
        support=context.geom.support_boundary,
        points=context.points,
        structural_damping_scale=context.structural_damping_scale,
        isotropic_basis=not orthotropic,
        clamped=clamped,
    )


def build_backed_rubber(context: BodyContext) -> AssemblySpec:
    load, _ = _load_parts(context)
    return backed_rubber_scene(
        material=context.mat,
        dims_m=context.geom.dims_m,
        thickness_m=_thickness(context.geom),
        support=context.geom.support_boundary,
        load_radius_m=load.radius_m,
        points=context.points,
    )


def build_porous(context: BodyContext) -> AssemblySpec:
    if context.contact_load and (
            context.geom.support_boundary == "table_resting"):
        load, mat = _load_parts(context)
        return loaded_porous_scene(
            material=context.mat,
            dims_m=context.geom.dims_m,
            thickness_m=_thickness(context.geom),
            load_material=mat,
            load_radius_m=load.radius_m,
            load_mass_kg=load.mass_kg,
            points=context.points,
        )
    return porous_pad_scene(
        material=context.mat,
        dims_m=context.geom.dims_m,
        points=context.points,
    )


def _drive_mass(context: BodyContext) -> float:
    """The local mass a family refers its point drive to.

    A body with a pressing partner states the partner's participating mass;
    a free body refers the drive to its own mass. Both are the same rule the
    body resonator's pickup uses, so the scene and the body agree.
    """
    load = context.contact_load
    if not load:
        return float(context.geom.mass_kg)
    from ..modal.plate import _participating_mass

    return float(_participating_mass(context.mat, context.geom, load[0]))


def build_block(context: BodyContext) -> AssemblySpec:
    """A block that states its indenting face and its rest states its foot.

    A member of a group is compiled on its own: the group's contact carries
    it, so the block does not bind four feet to the ground itself.
    """
    resting = (not context.bound
               and context.geom.face_indentation
               and context.geom.support_boundary == "table_resting")
    return solid_block_scene(
        material=context.mat,
        dims_m=context.geom.dims_m,
        points=context.points,
        local_mass_kg=_drive_mass(context),
        resting=resting,
        table_material=(_material_name(context.support_table)
                        if resting else ""),
        body_mass_kg=context.geom.mass_kg,
        grain_axis=context.geom.grain_axis,
    )


def build_sphere(context: BodyContext) -> AssemblySpec:
    return solid_sphere_scene(
        material=context.mat,
        radius_m=context.geom.dims_m[0],
        points=context.points,
        local_mass_kg=_drive_mass(context),
    )


def build_wire_rack(context: BodyContext) -> AssemblySpec:
    length, diameter, _ = context.geom.dims_m
    return wire_rack_scene(
        material=context.mat,
        length_m=length,
        diameter_m=diameter,
        points=context.points,
    )


def build_cylinder(context: BodyContext) -> AssemblySpec:
    radius, length, _ = context.geom.dims_m
    return solid_cylinder_scene(
        material=context.mat,
        radius_m=radius,
        length_m=length,
        points=context.points,
    )


def build_tread(context: BodyContext) -> AssemblySpec:
    length, width, thickness = context.geom.dims_m
    return stair_tread_scene(
        material=context.mat,
        length_m=length,
        width_m=width,
        thickness_m=thickness,
        boundary="clamped",
        points=context.points,
    )


_CLAMPED = frozenset({"edge_clamped", "fixed_static"})


def _point_footprints(context: BodyContext) -> tuple[float, ...]:
    if context.strike_radii is not None:
        return tuple(float(value or context.contact_radius_m)
                     for value in context.strike_radii)
    if context.contact_radius_m is not None:
        return (float(context.contact_radius_m),) * len(context.points)
    return ()


def build_box(context: BodyContext) -> AssemblySpec:
    """The box is six panels sharing one air cavity, not a lid alone.

    Every panel is struck through the top panel's contact ports while all six
    radiate, so the scene states the object rather than the family's old
    single-panel stand-in. A body whose boundary says its edges are held
    rigidly gives every panel a clamped edge.
    """
    clamped = context.geom.support_boundary in _CLAMPED
    spec = box_scene(
        material=context.mat,
        dims_m=context.geom.dims_m,
        thickness_m=_thickness(context.geom),
        points=context.points,
        panel_mass_kg=context.geom.modal_mass_kg,
        panel_boundary="clamped" if clamped else "simply_supported",
        point_footprints_m=_point_footprints(context),
    )
    return panel_cells(spec, context.strike_radii)


def build_vessel(context: BodyContext) -> AssemblySpec:
    radius, height, gauge = context.geom.dims_m
    return vessel_scene(
        material=context.mat,
        radius_m=radius,
        height_m=height,
        thickness_m=gauge,
        floor_thickness_m=context.geom.wall_thickness_m or None,
        points=context.points,
        mount_damping_ns_m=context.geom.mount_damping_ns_m,
        structural_damping_scale=(
            1.0 if context.geom.support_boundary == "free"
            else context.structural_damping_scale),
    )


def _material_name(table) -> str:
    """The table material a resting scene states, when it rests on one."""
    if table is None:
        return ""
    prior = getattr(table, "material_prior", None)
    return prior.name if prior is not None else table.material


def _bowl_boundary(context: BodyContext) -> str:
    """The lip condition a bowl's own scene states.

    A bowl that is a member of a group is compiled alone: the group's
    contact binds it, so its own scene stays a free lip.
    """
    if context.bound:
        return "free"
    boundary = context.geom.support_boundary
    if boundary == "edge_clamped":
        return "clamped"
    if boundary == "table_resting":
        return "table_resting"
    return "free"


def build_bowl(context: BodyContext) -> AssemblySpec:
    radius, height, gauge = context.geom.dims_m
    boundary = _bowl_boundary(context)
    return bowl_scene(
        material=context.mat,
        radius_m=radius,
        height_m=height,
        thickness_m=gauge,
        boundary=boundary,
        points=context.points,
        local_mass_kg=_drive_mass(context),
        resolved_contact=context.resolved_contact,
        support_material=(_material_name(context.support_table)
                          if boundary == "table_resting" else ""),
    )


def build_wall(context: BodyContext) -> AssemblySpec:
    width, height, thickness = context.geom.dims_m
    table = context.support_table
    return wall_scene(
        material=context.mat,
        width_m=width,
        height_m=height,
        thickness_m=thickness,
        points=context.points,
        support_material=_material_name(table),
        support_thickness_m=None if table is None else (
            table.wall_thickness_m or table.dims_m[2]),
        support_areal_mass_kg_m2=None if table is None else (
            table.mass_kg / table.area_m2),
    )


def build_rail(context: BodyContext) -> AssemblySpec:
    return rail_scene(
        material=context.mat,
        dims_m=context.geom.dims_m,
        thickness_m=_thickness(context.geom),
        rail_spacing_m=context.geom.rail_spacing_m,
        rail_radius_m=context.geom.rail_radius_m or _RAIL_RADIUS_M,
        points=context.points,
    )
