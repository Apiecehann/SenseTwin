"""Rigid pair fields and rail fixtures for scene bodies."""
from __future__ import annotations

import math
from pathlib import Path

from ..material.si.catalog import resolve_si_material
from .body_shapes import _declared_triple, _positive, body_geometry
from .materials import tabletop_material_name
from .numbers import _is_finite_number
from .usd.usda_read import read_asset


_DENSITY_PRIORS = {"primary": "source_density_kg_m3",
                   "secondary": "support_density_kg_m3"}


def _target_density(prefix, protocol, body, material) -> float:
    """Protocol density prior for a missing envelope, else the material's."""
    value = protocol.get(_DENSITY_PRIORS[prefix])
    if _positive(value):
        return float(value)
    return resolve_si_material(material).density_kg_m3


def _equal_volume_dims(prefix, body, protocol, mass, material):
    """Equal-volume cube for a block that declares no envelope."""
    density = _target_density(prefix, protocol, body, material)
    side = ((body.get("mass_kg") or mass)/density)**(1.0/3.0)
    return (side,)*3


def _declared_envelope(body, dims, collider):
    """Declared or collider envelope of a block or plate."""
    authored = _declared_triple(body)
    if authored:
        return authored, "physical_spec"
    if dims is None and collider.get("dims_m"):
        return collider["dims_m"], collider["basis"]
    return dims, "physical_spec"


def _soft_wood(prior, modulus) -> bool:
    """A support modulus well below the wood prior is an indentation modulus."""
    return prior.category == "wood" and modulus <= .35*prior.youngs_pa


def _support_moduli(pair, material, boundary):
    """Rail support bending or indentation modulus, keyed by boundary."""
    if boundary != "rail_supported":
        return {}
    modulus = pair.get("support_youngs_modulus_pa")
    prior = resolve_si_material(material)
    if modulus and _soft_wood(prior, modulus):
        return {"support_indentation_modulus_pa": modulus}
    return {"support_flexural_modulus_pa": modulus}


def _body_fields(prefix, key, body, pair, protocol, bodies):
    """Geometry, material and mass fields of one body of the pair."""
    material = resolve_si_material(
        pair.get(key + "_material") or body["material"]).name
    mass = pair.get(key + "_mass_kg", body.get("mass_kg"))
    shape, dims, radius, boundary = body_geometry(
        body, protocol, mass, material)
    basis = "physical_spec"
    if shape in ("solid_block", "flat_plate"):
        collider = (bodies or {}).get(key, {})
        dims, basis = _declared_envelope(body, dims, collider)
    if dims is None and shape == "solid_block" and _positive(mass):
        # Missing mesh envelope. Apply the protocol density to the specimen
        # only, never leaking it into the support's equal-volume fallback.
        dims = _equal_volume_dims(prefix, body, protocol, mass, material)
        basis = "equal_volume_cube"
    fields = {
        prefix + "_geometry_basis": basis,
        prefix + "_shape": shape,
        prefix + "_material": material,
        prefix + "_dims_m": dims,
        prefix + "_radius_m": radius,
        prefix + "_is_static": mass is None,
    }
    fields["mass_kg" if prefix == "primary" else "target_mass_kg"] = mass
    if prefix == "secondary":
        fields["support_boundary_b"] = boundary
        fields.update(_support_moduli(pair, material, boundary))
    return fields


def _table_backing_fields(fields, backing):
    """Bench material of a table-role secondary support."""
    fields["slide_body_is_secondary"] = (
        "target block slide" in backing.get("geometry_note", "").lower())
    fields["support_table_material"] = tabletop_material_name(
        backing.get("material"))
    fields["slide_surface_material"] = fields["support_table_material"]


def _platform_fields(fields, backing, protocol):
    """A separate launch platform owns the sliding interface."""
    _, dims, _, _ = body_geometry(backing, protocol, None, backing["material"])
    fields.update(separate_slide_surface=True,
                  slide_surface_material=backing["material"],
                  slide_dims_m=dims)


def _tabletop_slide_pair(spec, pair, fields) -> bool:
    """A sliding specimen standing on a tabletop block borrows the bench."""
    note = spec["support"].get("geometry_note", "").lower()
    return ("tabletop" in note
            and fields["secondary_shape"] == "solid_block"
            and not fields["secondary_is_static"]
            and "slide" in pair.get("power_source", ""))


def _wood_floor_specimen(spec) -> bool:
    note = spec["specimen"].get("geometry_note", "").lower()
    return "wood-floor tabletop" in note


def _slide_surface_fields(spec, pair, fields, protocol, bodies, backing, role):
    """Sliding surface implied by the support role."""
    if "platform" in role:
        _platform_fields(fields, backing, protocol)
        return
    if _tabletop_slide_pair(spec, pair, fields):
        table = spec.get("table") or (bodies or {}).get("table") or {}
        fields.setdefault("support_table_material",
                          tabletop_material_name(table.get("material")))
        return
    if _wood_floor_specimen(spec):
        fields["support_table_material"] = "hardwood"


def _support_role_fields(spec, pair, fields, protocol, bodies):
    """Bench and platform fields implied by the secondary support record."""
    backing = spec.get("secondary_support") or {}
    role = backing.get("role", "")
    fields["rolling_friction_m"] = pair.get("mu_rolling_m")
    fields["source_damping_scale"] = pair.get("damping_scale")
    if role:
        fields["slide_mu_override"] = pair.get("secondary_mu_sliding")
    if "table" in role:
        _table_backing_fields(fields, backing)
    _slide_surface_fields(spec, pair, fields, protocol, bodies, backing, role)


def _wire_rack_dims(fields):
    """Wire rack envelope from the specimen radius and rail thickness."""
    if fields["secondary_shape"] != "wire_rack":
        return None
    primary, wire = fields["primary_radius_m"], fields["secondary_radius_m"]
    if not (primary and wire):
        return None
    return (2.0*primary, 2.0*wire, 2.0*wire)


def _reduced_interface_fields(spec, pair, fields, protocol, b):
    """Shared interface scalars of the resolved pair."""
    fields.update(
        reduced_contact_radius_m=pair.get(
            "reduced_contact_radius_m", spec.get("reduced_contact_radius_m")),
        contact_mu=pair.get("mu_sliding", spec.get("mu_sliding", 0.35)),
        secondary_is_modal_mass=("effective modal mass"
                                 in b.get("mass_source", "").lower()),
        secondary_total_mass_kg=protocol.get("box_mass_kg"),
        mat_thickness_m=protocol.get("mat_thickness_m"),
        is_rolling_cascade=("rolling" in pair.get("power_source", "")
                            and fields["secondary_shape"] == "stair_tread"),
    )
    wire_dims = _wire_rack_dims(fields)
    if wire_dims is not None:
        fields["secondary_dims_m"] = wire_dims


_CATCH_SELECTORS = {"porcelain_plate": "plate",
                    "metal_catch_plate": "catchplate"}


def _selector_kd_values(props, selector):
    """Dashpot values of the interfaces the selector names."""
    return [float(v["kd"]) for k, v in props.items()
            if selector in k.lower() and isinstance(v, dict)
            and _is_finite_number(v.get("kd"))]


def _selected_contact_kd(props, selector):
    """Dashpot every matching interface agrees on, if any."""
    values = _selector_kd_values(props, selector)
    if not values or any(kd != values[0] for kd in values):
        return None
    return values[0]


def _contact_kd_fields(protocol, fields, b):
    """A dedicated catch collider owns the landing dashpot."""
    selector = _CATCH_SELECTORS.get(b.get("role"))
    if selector:
        selected = _selected_contact_kd(
            protocol.get("contact_materials", {}), selector)
        if selected is not None:
            fields["contact_kd"] = selected
    # The top-level protocol dashpot is a fallback only when the selected
    # interface supplied none.
    if "contact_kd" not in fields and _is_finite_number(
            protocol.get("contact_kd")):
        fields["contact_kd"] = float(protocol["contact_kd"])


def rigid_fields(spec, selection, protocol, bodies=None):
    """Resolve the rigid pair fields of the selected spec variant."""
    a, b = spec["specimen"], spec["support"]
    pair = spec.get("variants", {}).get(selection, {})
    fields = {}
    for prefix, key, body in (("primary", "specimen", a),
                              ("secondary", "support", b)):
        fields.update(_body_fields(prefix, key, body, pair, protocol, bodies))
    _support_role_fields(spec, pair, fields, protocol, bodies)
    _reduced_interface_fields(spec, pair, fields, protocol, b)
    _contact_kd_fields(protocol, fields, b)
    return fields

def rail_fixture_fields(geometry, bodies, asset_root, fixture_path=None):
    """Resolve a separate two-rail fixture even when the release has only a physical spec."""
    fixtures = [body for body in bodies.values() if body.get("rail_bounds_m")]
    if fixture_path:
        fixture = read_asset(fixture_path)
        if fixture.get("rail_bounds_m"):
            fixtures = [fixture]
    if not fixtures and asset_root:
        board_dims = geometry.get("secondary_dims_m")
        for path in (Path(asset_root) / "assets" / "models").glob("*/*Fixture.usda"):
            board = path.with_name("AudioSupport.usda")
            if board.is_file() and board_dims:
                dims = read_asset(board).get("dims_m", ())
                if len(dims) == 3 and all(math.isclose(x, y, abs_tol=1e-6) for x, y in zip(dims, board_dims)):
                    data = read_asset(path)
                    if data.get("rail_bounds_m"):
                        fixtures.append(data)
    # Standard simulator workbench envelope (TaskSceneCfg). A scene collider takes precedence.
    table = bodies.get("table", {})
    result = dict(
        support_table_material=table.get("material") or "hardwood",
        table_dims_m=table.get("dims_m") or (1.20, 0.80, 0.05),
    )
    if len(fixtures) == 1:
        bounds = fixtures[0]["rail_bounds_m"]
        base = fixtures[0].get("floor_dims_m")
        board_dims = geometry.get("secondary_dims_m")
        if len(bounds) == 2 and base and board_dims:
            c0 = ((bounds[0][0][0] + bounds[0][1][0]) / 2.0, (bounds[0][0][1] + bounds[0][1][1]) / 2.0)
            c1 = ((bounds[1][0][0] + bounds[1][1][0]) / 2.0, (bounds[1][0][1] + bounds[1][1][1]) / 2.0)
            dx, dy = abs(c0[0] - c1[0]), abs(c0[1] - c1[1])
            sep_axis = 0 if dx >= dy else 1
            run_axis = 1 - sep_axis
            spacing = math.hypot(dx, dy)
            board_span = board_dims[sep_axis]
            if 0.0 < spacing < board_span:
                radii = [max((hi[2] - lo[2]) / 2.0, 0.0) for lo, hi in bounds]
                rail_vol = sum(
                    math.pi * (rad ** 2) * max(hi[run_axis] - lo[run_axis], 0.0)
                    for rad, (lo, hi) in zip(radii, bounds)
                )
                volume = math.prod(base) + rail_vol
                radius = sum(radii) / len(radii)
                result.update(
                    rail_spacing_m=spacing,
                    rail_sep_axis=sep_axis,
                    fixture_footprint_m=tuple(base[:2]),
                    fixture_thickness_m=base[2],
                    rail_radius_m=radius,
                    fixture_mass_kg=fixtures[0].get("mass_kg")
                    or resolve_si_material("steel").density_kg_m3 * volume,
                )
    return result
