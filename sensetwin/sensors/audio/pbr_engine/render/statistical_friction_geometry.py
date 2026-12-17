"""Resolve authoritative group geometry and provenance for slide plans."""
from __future__ import annotations

from ..physics.bodies import BodyGeometrySpec
from ..material.si.catalog import resolve_si_material

_SHAPES = {
    "plate": "flat_plate", "thick_plate": "flat_plate",
    "cap": "solid_sphere", "shell": "thin_bowl_shell",
    "solid": "solid_block", "beam": "solid_block", "rod": "solid_block",
}
_BOUNDARIES = {"free": "free", "clamped": "clamped",
               "simply_supported": "simply_supported"}


def member_element(objects, member, port=""):
    """Select the named element without inferring unstated metrology."""
    obj = next((item for item in objects if item.id == member), None)
    if obj is None:
        raise ValueError(f"Unknown friction member {member!r}")
    elements = tuple(obj.spec.elements)
    if not elements:
        raise ValueError(f"Member {member!r} has no elements")
    parts = port.split(".")
    prefix = ".".join(parts[1:-1] if len(parts) >= 3 else parts[:-1])
    element = next((item for item in elements if item.id == prefix), None)
    if element is None:
        raise ValueError(
            f"Object {member!r}, port {port!r}: unknown element {prefix!r}"
        )
    return obj, element


def body_geometry(obj, element) -> BodyGeometrySpec:
    """Use GroupObject mass as authority; element data supplies shape."""
    boundary = _boundary(obj, element)
    prior = resolve_si_material(element.material)
    return BodyGeometrySpec(
        material=prior.name,
        shape=_SHAPES.get(element.kind, "solid_block"),
        mass_kg=float(obj.mass_kg), dims_m=tuple(element.dims_m),
        wall_thickness_m=float(element.thickness_m or 0.0),
        support_boundary=boundary, is_static=bool(obj.is_static),
        modal_mass_kg=element.modal_mass_kg,
        grain_axis=element.grain_axis,
        material_prior=prior)


def _boundary(obj, element):
    if bool(getattr(element, "resting", False)):
        return "table_resting"
    stated = _BOUNDARIES.get(element.boundary, "free")
    # is_static is kinematic grounding, never an edge-clamping statement.
    return stated


def geometry_audit(objects, member, port, obs=None):
    """Expose mass/density/material/boundary provenance for one member."""
    obj, element = member_element(objects, member, port)
    geom = body_geometry(obj, element)
    return {
        "member": member, "port": port,
        "mass_kg": geom.mass_kg,
        "mass_source": "GroupObject.mass_kg",
        "observation_mass_kg": getattr(obs, "mass_kg", None),
        "observation_mass_used": False,
        "density_kg_m3": _density(geom),
        "density_source": "material_prior_audit_only",
        "material": element.material,
        "material_source": "ElementSpec.material",
        "boundary": geom.support_boundary,
        "boundary_source": _boundary_source(obj, element),
        "shape": geom.shape, "dims_m": list(geom.dims_m),
        "is_static": geom.is_static,
        "is_static_meaning": "kinematic_ground_only",
    }


def _density(geom):
    return float(geom.material_prior.density_kg_m3)


def _boundary_source(obj, element):
    if getattr(element, "resting", False):
        return "ElementSpec.resting"
    if element.boundary in _BOUNDARIES:
        return "ElementSpec.boundary"
    return "unknown_free"


def pair_geometry_audit(objects, evidence, obs=None):
    return tuple(geometry_audit(objects, member, port, obs)
                 for member, port in ((evidence.member_a, evidence.port_a),
                                      (evidence.member_b, evidence.port_b)))


def geometry_dicts(objects, evidence):
    obj_a, elem_a = member_element(objects, evidence.member_a,
                                  evidence.port_a)
    obj_b, elem_b = member_element(objects, evidence.member_b,
                                  evidence.port_b)
    return (body_geometry(obj_a, elem_a), body_geometry(obj_b, elem_b))
