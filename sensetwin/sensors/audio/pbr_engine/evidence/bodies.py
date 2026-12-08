"""Body geometry, rigid fields and rail fixtures."""
from __future__ import annotations

import math
import re
from ..material.si.catalog import resolve_si_material
from .usd.usda_read import read_asset
from pathlib import Path

from .assets import _modal_dims_for_shape
from .materials import tabletop_material_name
from .numbers import _is_finite_number, _number


def body_geometry(body, protocol, mass, material):
    role = body.get("role", "").lower()
    note = " ".join(str(body.get(k, "")) for k in ("mass_source", "geometry_note")).lower()
    r = body.get("characteristic_radius_m")
    radius = _number(r"\br\s*=\s*([\d.]+)\s*mm", note)
    height = _number(r"\bh\s*=\s*([\d.]+)\s*mm", note)
    radius = radius / 1000.0 if radius else r
    height = height / 1000.0 if height else None
    block = re.search(r"(\d+(?:\.\d+)?)\s*[x×]\s*(\d+(?:\.\d+)?)\s*[x×]\s*(\d+(?:\.\d+)?)\s*mm", note)
    dims = tuple(float(v) / 1000.0 for v in block.groups()) if block else None
    authored = body.get("dims_m") or body.get("size_m")
    if authored and isinstance(authored, (list, tuple)) and len(authored) == 3 and all(_is_finite_number(v) and float(v) > 0 for v in authored):
        authored_dims = tuple(float(v) for v in authored)
    else:
        authored_dims = None

    shape, boundary = "solid_block", "table_resting"
    if "rail_supported" in role:
        shape, boundary = "flat_plate", "rail_supported"
        dims = authored_dims or dims
    elif "wire_rack" in role:
        shape, boundary = "wire_rack", "wire_rack"
        # Unsupported length is inferred from the dish envelope by the caller.
    elif "wall" in role:
        shape, boundary = "fixed_wall", "fixed_static"
        xyz = protocol.get("wall_size_m") or authored_dims or dims
        if xyz:
            dims, _ = _modal_dims_for_shape(body, shape, xyz)
    elif "catch_plate" in role:
        shape, boundary = "flat_plate", "fixed_static"
        dims = authored_dims or dims or (0.4, 0.4, 0.008)
    elif "tread" in role:
        shape, boundary = "stair_tread", "fixed_static"
        bounds = protocol.get("step_bounds_m", ())
        spans = sorted(end - start for start, end in bounds if end > start)
        depth = spans[len(spans) // 2] if spans else r
        if _is_finite_number(r) and r > 0 and _is_finite_number(depth) and depth > 0:
            dims = (2.0 * float(r), float(depth), float(depth))
    elif "domino" in role:
        dims = tuple(sorted(protocol["domino_size_m"], reverse=True)) if protocol.get("domino_size_m") else (authored_dims or dims)
    elif "hollow_wood_box_lid" in role:
        shape, boundary = "closed_hollow_box", "edge_clamped"
        if protocol.get("box_size_m"):
            dims = tuple(float(v) for v in protocol["box_size_m"])
        elif authored_dims:
            dims = authored_dims
    elif "fabric_mat" in role:
        shape = "porous_mat"
        mat_th = protocol.get("mat_thickness_m")
        if _is_finite_number(r) and r > 0 and _is_finite_number(mat_th) and mat_th > 0:
            dims = (float(r), float(r), float(mat_th))
        elif authored_dims:
            dims = authored_dims
    elif any(k in role for k in ("tumbler", "chime_cup", "dish", "porcelain_plate", "bowl")):
        shape = "open_cyl_vessel" if "tumbler" in role or "chime_cup" in role else "thin_bowl_shell"
        if _is_finite_number(radius) and float(radius) > 0:
            rad = float(radius)
            h_val = height or protocol.get("plate_height_m") or 0.28 * rad
            if _is_finite_number(mass) and float(mass) > 0 and _is_finite_number(h_val) and float(h_val) > 0:
                density = resolve_si_material(material).density_kg_m3
                area = math.pi * (rad ** 2 + (2.0 * rad * float(h_val) if shape == "open_cyl_vessel" else float(h_val) ** 2))
                dims = (rad, float(h_val), float(mass) / (density * area))
            elif authored_dims:
                dims = authored_dims
        elif authored_dims:
            dims = authored_dims
    elif "cylinder" in note or "slender_striker" in role:
        shape = "solid_cylinder"
        # A rounded tip and the equivalent shaft have distinct radii.
        shaft = radius
        if height is None and _is_finite_number(mass) and float(mass) > 0:
            volume = float(mass) / resolve_si_material(material).density_kg_m3
            height = 2.0 * protocol.get("tool_half_height", 0.0) or 8.0 * (volume / (8.0 * math.pi)) ** (1.0 / 3.0)
            shaft = math.sqrt(volume / (math.pi * height))
        if _is_finite_number(shaft) and float(shaft) > 0 and _is_finite_number(height) and float(height) > 0:
            dims = (float(shaft), float(height), float(shaft))
        elif authored_dims:
            dims = authored_dims
    elif any(k in role for k in ("sphere", "bob", "ball", "mallet")):
        shape = "solid_sphere"
        if _is_finite_number(radius) and float(radius) > 0:
            dims = (float(radius),) * 3
        elif authored_dims:
            dims = authored_dims
    elif dims is None:
        side = _number(r"\b(\d+(?:\.\d+)?)\s*mm\s+(?:bevelled\s+|solid\s+|wood\s+|hardwood\s+|lower\s+)*(?:cube|block)\b", note)
        if side:
            dims = (side / 1000.0,) * 3
    return shape, dims, radius, boundary

def rigid_fields(spec, selection, protocol, bodies=None):
    a, b = spec["specimen"], spec["support"]
    pair = spec.get("variants", {}).get(selection, {})
    fields = {}
    for prefix, key, body in (("primary", "specimen", a), ("secondary", "support", b)):
        mat = resolve_si_material(pair.get(key + "_material") or body["material"]).name
        mass = pair.get(key + "_mass_kg", body.get("mass_kg"))
        shape, dims, radius, boundary = body_geometry(body, protocol, mass, mat)
        fields[prefix + "_geometry_basis"] = "physical_spec"
        authored = body.get("dims_m") or body.get("size_m")
        collider = (bodies or {}).get(key, {})
        if shape in ("solid_block", "flat_plate"):
            if authored and isinstance(authored, (list, tuple)) and len(authored) == 3:
                dims = tuple(map(float, authored))
            elif dims is None and collider.get("dims_m"):
                dims = collider["dims_m"]
                fields[prefix + "_geometry_basis"] = collider["basis"]
        if dims is None and shape == "solid_block" and _is_finite_number(mass) and float(mass) > 0:
            # Missing mesh envelope. Apply source_density_kg_m3 to the specimen only,
            # never leaking specimen density into the support's equal-volume fallback.
            if prefix == "primary" and _is_finite_number(protocol.get("source_density_kg_m3")) and protocol["source_density_kg_m3"] > 0:
                density = float(protocol["source_density_kg_m3"])
            elif prefix == "secondary" and _is_finite_number(protocol.get("support_density_kg_m3")) and protocol["support_density_kg_m3"] > 0:
                density = float(protocol["support_density_kg_m3"])
            else:
                density = resolve_si_material(body["material"]).density_kg_m3
            equivalent_side = ((body.get("mass_kg") or mass) / density) ** (1.0 / 3.0)
            dims = (equivalent_side,) * 3
            fields[prefix + "_geometry_basis"] = "equal_volume_cube"
        fields.update({
            prefix + "_shape": shape,
            prefix + "_material": mat,
            prefix + "_dims_m": dims,
            prefix + "_radius_m": radius,
            prefix + "_is_static": mass is None,
        })
        fields["mass_kg" if prefix == "primary" else "target_mass_kg"] = mass
        if prefix == "secondary":
            fields["support_boundary_b"] = boundary
            if boundary == "rail_supported":
                modulus = pair.get("support_youngs_modulus_pa")
                prior = resolve_si_material(mat)
                if modulus and prior.category == "wood" and modulus <= .35 * prior.youngs_pa:
                    fields["support_indentation_modulus_pa"] = modulus
                else:
                    fields["support_flexural_modulus_pa"] = modulus
    backing = spec.get("secondary_support") or {}
    role = backing.get("role", "")
    fields["rolling_friction_m"] = pair.get("mu_rolling_m")
    fields["source_damping_scale"] = pair.get("damping_scale")
    if role:
        fields["slide_mu_override"] = pair.get("secondary_mu_sliding")
    if "table" in role:
        fields["slide_body_is_secondary"] = "target block slide" in backing.get("geometry_note", "").lower()
        fields["support_table_material"] = tabletop_material_name(backing.get("material"))
        fields["slide_surface_material"] = fields["support_table_material"]
    if "platform" in role:
        _, dims, _, _ = body_geometry(backing, protocol, None, backing["material"])
        fields.update(separate_slide_surface=True, slide_surface_material=backing["material"], slide_dims_m=dims)
    elif ("tabletop" in b.get("geometry_note", "").lower() and fields["secondary_shape"] == "solid_block"
          and not fields["secondary_is_static"] and "slide" in pair.get("power_source", "")):
        table = spec.get("table") or (bodies or {}).get("table") or {}
        fields.setdefault("support_table_material", tabletop_material_name(table.get("material")))
    elif "wood-floor tabletop" in a.get("geometry_note", "").lower():
        fields["support_table_material"] = "hardwood"
    fields.update(
        reduced_contact_radius_m=pair.get("reduced_contact_radius_m", spec.get("reduced_contact_radius_m")),
        contact_mu=pair.get("mu_sliding", spec.get("mu_sliding", 0.35)),
        secondary_is_modal_mass="effective modal mass" in b.get("mass_source", "").lower(),
        secondary_total_mass_kg=protocol.get("box_mass_kg"),
        mat_thickness_m=protocol.get("mat_thickness_m"),
        is_rolling_cascade="rolling" in pair.get("power_source", "") and fields["secondary_shape"] == "stair_tread",
    )
    if fields["secondary_shape"] == "wire_rack" and fields["primary_radius_m"] and fields["secondary_radius_m"]:
        wire = fields["secondary_radius_m"]
        fields["secondary_dims_m"] = (2.0 * fields["primary_radius_m"], 2.0 * wire, 2.0 * wire)
    props = protocol.get("contact_materials", {})
    # A dedicated catch collider owns the landing dashpot. The launch
    # platform owns the sliding interface, even when both are static.
    selector = {"porcelain_plate": "plate", "metal_catch_plate": "catchplate"}.get(b.get("role"))
    if selector:
        selected = [
            float(v["kd"])
            for k, v in props.items()
            if selector in k.lower() and isinstance(v, dict) and _is_finite_number(v.get("kd"))
        ]
        if selected and all(kd == selected[0] for kd in selected):
            fields["contact_kd"] = selected[0]
    # Top-level protocol contact_kd is a fallback only when the selected interface supplied none.
    if "contact_kd" not in fields and _is_finite_number(protocol.get("contact_kd")):
        fields["contact_kd"] = float(protocol["contact_kd"])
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
