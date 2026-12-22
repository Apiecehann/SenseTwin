"""Declared shape and envelope resolution for scene bodies."""
from __future__ import annotations
from .numbers import converted, scaled

from ..core.numeric import numeric

import re
from dataclasses import dataclass

from ..material.si.catalog import resolve_si_material
from .assets import _modal_dims_for_shape
from .numbers import _is_finite_number, _number


@dataclass(frozen=True)
class _ShapeQuery:
    """Body record and the measures the shape resolvers read."""

    body: dict
    protocol: dict
    mass: object
    material: str
    role: str
    note: str
    raw_radius: object
    radius: object
    height: object
    dims: tuple | None
    authored: tuple | None


def _positive(value) -> bool:
    """Finite and strictly positive."""
    return bool(_is_finite_number(value) and value > 0)


def _dims_triple(value) -> bool:
    """True when a record carries a three-component envelope."""
    return isinstance(value, (list, tuple)) and len(value) == 3


def _declared_triple(body):
    """Authored envelope from a body record, if it is a numeric triple."""
    value = body.get("dims_m") or body.get("size_m")
    if not _dims_triple(value):
        return None
    return tuple(float(v) for v in value)


def _positive_triple(body):
    """Authored envelope usable as geometry: finite and strictly positive."""
    triple = _declared_triple(body)
    if triple is None or not all(_positive(v) for v in triple):
        return None
    return triple


def _metres(*millimetres):
    return converted(millimetres, 1., 1000., -1)


def _measure(value, fallback=None):
    return _metres(value)[0] if value else fallback


def _shape_query(body, protocol, mass, material) -> _ShapeQuery:
    """Read the note, radius and envelope every resolver needs."""
    role = body.get("role", "").lower()
    note = " ".join(str(body.get(k, "")) for k in
                    ("mass_source", "geometry_note")).lower()
    raw_radius = body.get("characteristic_radius_m")
    radius_mm = _number(r"\br\s*=\s*([\d.]+)\s*mm", note)
    height_mm = _number(r"\bh\s*=\s*([\d.]+)\s*mm", note)
    block = re.search(r"(\d+(?:\.\d+)?)\s*[x×]\s*(\d+(?:\.\d+)?)\s*"
                      r"[x×]\s*(\d+(?:\.\d+)?)\s*mm", note)
    dims = _metres(*block.groups()) if block else None
    return _ShapeQuery(
        body=body, protocol=protocol, mass=mass, material=material,
        role=role, note=note, raw_radius=raw_radius,
        radius=_measure(radius_mm, raw_radius),
        height=_measure(height_mm),
        dims=dims, authored=_positive_triple(body))


def _rail_plate(q):
    if "rail_supported" not in q.role:
        return None
    return "flat_plate", q.authored or q.dims, "rail_supported"


def _wire_rack(q):
    if "wire_rack" not in q.role:
        return None
    # Unsupported length is inferred from the dish envelope by the caller.
    return "wire_rack", q.dims, "wire_rack"


def _fixed_wall(q):
    if "wall" not in q.role:
        return None
    xyz = q.protocol.get("wall_size_m") or q.authored or q.dims
    dims = q.dims
    if xyz:
        dims, _ = _modal_dims_for_shape(q.body, "fixed_wall", xyz)
    return "fixed_wall", dims, "fixed_static"


def _catch_plate(q):
    if "catch_plate" not in q.role:
        return None
    return ("flat_plate", q.authored or q.dims or (0.4, 0.4, 0.008),
            "fixed_static")


def _tread_depth(q):
    bounds = q.protocol.get("step_bounds_m", ())
    if bounds:
        return float(numeric(635, [0], bounds, 1)[0]) or q.raw_radius
    return q.raw_radius


def _stair_tread(q):
    if "tread" not in q.role:
        return None
    depth = _tread_depth(q)
    dims = q.dims
    if _positive(q.raw_radius) and _positive(depth):
        dims = (scaled(q.raw_radius, 2.), float(depth), float(depth))
    return "stair_tread", dims, "fixed_static"


def _domino(q):
    if "domino" not in q.role:
        return None
    size = q.protocol.get("domino_size_m")
    dims = q.authored or q.dims
    if size:
        dims = tuple(sorted(size, reverse=True))
    return "solid_block", dims, "table_resting"


def _hollow_box(q):
    if "hollow_wood_box_lid" not in q.role:
        return None
    dims = q.authored or q.dims
    if q.protocol.get("box_size_m"):
        dims = tuple(float(v) for v in q.protocol["box_size_m"])
    return "closed_hollow_box", dims, "edge_clamped"


def _porous_mat(q):
    if "fabric_mat" not in q.role:
        return None
    thickness = q.protocol.get("mat_thickness_m")
    dims = q.authored or q.dims
    if _positive(q.raw_radius) and _positive(thickness):
        dims = (float(q.raw_radius), float(q.raw_radius), float(thickness))
    return "porous_mat", dims, "table_resting"


_VESSEL_ROLES = ("tumbler", "chime_cup", "dish", "porcelain_plate", "bowl")


def _vessel_shell(q):
    if not any(key in q.role for key in _VESSEL_ROLES):
        return None
    shape = ("open_cyl_vessel" if "tumbler" in q.role or "chime_cup" in q.role
             else "thin_bowl_shell")
    return shape, _vessel_dims(q, shape), "table_resting"


def _vessel_dims(q, shape):
    """Wall gauge from the displaced mass and the wetted shell area."""
    if not _positive(q.radius):
        return q.authored or q.dims
    rad = float(q.radius)
    height = q.height or q.protocol.get("plate_height_m") or scaled(rad, .28)
    if not (_positive(q.mass) and _positive(height)):
        return q.authored or q.dims
    density = resolve_si_material(q.material).density_kg_m3
    params = [shape == "open_cyl_vessel"]
    gauge = numeric(623, params, [rad, height, q.mass, density], 1)
    return rad, float(height), float(gauge[0])


def _slender_cylinder(q):
    if not ("cylinder" in q.note or "slender_striker" in q.role):
        return None
    shaft, height = _shaft_dimensions(q)
    return "solid_cylinder", _cylinder_dims(q, shaft, height), "table_resting"


def _shaft_dimensions(q):
    """A rounded tip and the equivalent shaft have distinct radii."""
    if q.height is not None or not _positive(q.mass):
        return q.radius, q.height
    density = resolve_si_material(q.material).density_kg_m3
    half_height = q.protocol.get("tool_half_height", 0.)
    return tuple(map(float, numeric(624, [half_height], [q.mass, density], 2)))


def _cylinder_dims(q, shaft, height):
    if _positive(shaft) and _positive(height):
        return float(shaft), float(height), float(shaft)
    return q.authored or q.dims


_SPHERE_ROLES = ("sphere", "bob", "ball", "mallet")


def _solid_sphere(q):
    if not any(key in q.role for key in _SPHERE_ROLES):
        return None
    dims = ((float(q.radius),)*3 if _positive(q.radius)
            else (q.authored or q.dims))
    return "solid_sphere", dims, "table_resting"


_SIDE_PATTERN = (r"\b(\d+(?:\.\d+)?)\s*mm\s+(?:bevelled\s+|solid\s+|wood\s+"
                 r"|hardwood\s+|lower\s+)*(?:cube|block)\b")


def _cube_dims(q):
    """A blocked record names its edge length in millimetres."""
    if q.dims is not None:
        return q.dims
    side = _number(_SIDE_PATTERN, q.note)
    return _metres(side)*3 if side else None


_SHAPE_RESOLVERS = (
    _rail_plate, _wire_rack, _fixed_wall, _catch_plate, _stair_tread,
    _domino, _hollow_box, _porous_mat, _vessel_shell, _slender_cylinder,
    _solid_sphere,
)


def body_geometry(body, protocol, mass, material):
    """Resolve the shape, envelope, radius and boundary of a scene body."""
    query = _shape_query(body, protocol, mass, material)
    for resolve in _SHAPE_RESOLVERS:
        resolved = resolve(query)
        if resolved is not None:
            shape, dims, boundary = resolved
            return shape, dims, query.radius, boundary
    return "solid_block", _cube_dims(query), query.radius, "table_resting"
