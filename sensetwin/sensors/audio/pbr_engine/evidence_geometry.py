"""Physical body identities and dimensions from simulator evidence (SI units)."""
from fnmatch import fnmatchcase
from functools import lru_cache
import json
import math
import os
from pathlib import Path
import re

import numpy as np
from scipy.spatial.transform import Rotation

from .si_materials import resolve_si_material
from .usd_geometry import component_geometry, read_asset


def _is_finite_number(val) -> bool:
    return not isinstance(val, bool) and isinstance(val, (int, float)) and math.isfinite(val)


def runtime_joint_drives(body, measured_names=()):
    """Resolve the effective PD coefficients against named articulation joints."""
    names = set(measured_names) | {name for name in body.get("init_state", {}).get("joint_pos", {})
                                   if re.fullmatch(r"[\w:-]+", name)}
    drives = {}
    for actuator in body.get("actuators", {}).values():
        for name in names:
            if not any(re.fullmatch(expr, name) for expr in actuator.get("joint_names_expr", ())):
                continue
            values = []
            for key in ("stiffness", "damping"):
                value = actuator.get(key)
                if isinstance(value, dict):
                    value = next((v for expr, v in value.items() if re.fullmatch(expr, name)), None)
                values.append(value if _is_finite_number(value) and value >= 0 else None)
            drives[name] = tuple(values)
    return drives


def _number(pattern, text):
    match = re.search(pattern, text, re.I)
    return float(match[1]) if match else None


def receiver_floor_dims(spawn):
    """Read the receiving face of an explicitly scaled rectangular USD collider."""
    scale = spawn.get("scale") or (1.0, 1.0, 1.0)
    if not (isinstance(scale, (list, tuple)) and len(scale) == 3 and all(_is_finite_number(s) for s in scale)):
        scale = (1.0, 1.0, 1.0)
    size = spawn.get("size")
    if isinstance(size, (list, tuple)) and len(size) == 3 and all(_is_finite_number(x) for x in size):
        dims = tuple(float(x) * abs(float(s)) for x, s in zip(size, scale))
        if all(math.isfinite(v) and v > 0 for v in dims):
            return dims
        return None
    source = str(spawn.get("usd_path") or "").replace("\\", "/")
    if not source:
        return None
    path = Path(source)
    # Collector configs can retain the workstation path after deployment.
    if not path.is_file() and "/assets/" in source:
        rel_asset = source.split("/assets/", 1)[1]
        env_root = os.environ.get("SENSETWIN_ASSET_ROOT")
        roots = [Path(env_root) / "assets"] if env_root else []
        roots.append(Path(__file__).resolve().parents[4] / "assets")
        for asset_dir in roots:
            cand = asset_dir / rel_asset
            if cand.is_file():
                path = cand
                break
    if path.suffix.lower() != ".usda" or not path.is_file():
        return None
    asset = read_asset(path)
    raw_dims = asset.get("floor_dims_m") or asset.get("dims_m")
    if raw_dims and len(raw_dims) == 3:
        dims = tuple(float(v) * abs(float(s)) for v, s in zip(raw_dims, scale))
        if all(math.isfinite(v) and v > 0 for v in dims):
            return dims
    return None


def tread_at_point(bounds, point, support_dims):
    """Locate a tread in the staircase's local XY frame at the strike time."""
    if not bounds:
        return None
    span = max(hi for _, hi in bounds) - min(lo for lo, _ in bounds)
    if support_dims:
        errors = [abs(extent - span) for extent in support_dims[:2]]
        if not math.isclose(*errors):
            axis = int(np.argmin(errors))
            return next((i for i, (lo, hi) in enumerate(bounds) if lo <= point[axis] < hi), None)
    # Some protocols give only longitudinal bounds. Prefer an in-bounds
    # coordinate away from the centreline over a small lateral offset.
    for coordinate in sorted(point[:2], key=abs, reverse=True):
        for i, (lo, hi) in enumerate(bounds):
            if lo <= coordinate < hi:
                return i
    return None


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


@lru_cache(maxsize=128)
def _json_document_bytes(raw: bytes):
    return json.loads(raw)


def config_document(path):
    return _json_document_bytes(Path(path).read_bytes())


_DESCRIPTIVE_ALIASES = {
    'wooden': 'wood',
    'oak': 'hardwood',
    'polymer': 'rigid_chute',
    'stainless': 'stainless_steel',
    'granite': 'mineral_stone',
    'metallic': 'metal',
    'brass': 'brass_mortise_lock',
    'woven': 'fabric',
    'sponge': 'open_cell_foam',
}


def material_name(text):
    """Resolve exact SI identifiers first, then unambiguous descriptive tokens."""
    raw = str(text or '').strip()
    if not raw:
        return None
    # 1. Try normalized whole identifier directly (preserves wood_hard_1, metal_1, soft_foam, etc.).
    norm = re.sub(r'[\s-]+', '_', raw.lower())
    try:
        return resolve_si_material(_DESCRIPTIVE_ALIASES.get(norm, norm)).name
    except KeyError:
        pass
    # 2. Try identifier tokens preserving underscores/digits (e.g., inside paths or tags).
    id_tokens = re.findall(r'[a-z][a-z0-9]*(?:_[a-z0-9]+)*', raw.lower())
    found = set()
    for tok in id_tokens:
        try:
            found.add(resolve_si_material(_DESCRIPTIVE_ALIASES.get(tok, tok)).name)
        except KeyError:
            continue
    if 'stainless_steel' in found:
        found.discard('steel')
    if len(found) == 1:
        return found.pop()
    if len(found) > 1:
        return None
    # 3. Try camelCase / alpha descriptive tokens (e.g., Wood001, Metal027, "Stainless Steel").
    words = re.sub(r'(?<=[a-z])(?=[A-Z])', ' ', raw)
    alpha_tokens = re.findall(r'[a-z]+', words.lower())
    # Also test adjacent 2-word and 3-word compound phrases (e.g. "soft foam", "open cell foam").
    for span in (3, 2):
        for idx in range(len(alpha_tokens) - span + 1):
            phrase = '_'.join(alpha_tokens[idx:idx + span])
            try:
                found.add(resolve_si_material(phrase).name)
            except KeyError:
                continue
    if len(found) == 1:
        return found.pop()
    if len(found) > 1:
        return None
    for token in alpha_tokens:
        try:
            found.add(resolve_si_material(_DESCRIPTIVE_ALIASES.get(token, token)).name)
        except KeyError:
            continue
    if 'stainless_steel' in found:
        found.discard('steel')
    return found.pop() if len(found) == 1 else None


def tabletop_material_name(text):
    return material_name(text) or "hardwood"


def _local_asset(source, directory, asset_root):
    name = str(source).replace('\\', '/')
    candidates = [directory / Path(name)]
    if asset_root:
        root = Path(asset_root)
        for marker in ('/assets/', '/temp/'):
            if marker in name:
                suffix = name.split(marker, 1)[1]
                candidates.extend((root / marker.strip('/') / suffix, root / suffix))
    return next((p for p in candidates if p.is_file()), None)


def _asset_key(name):
    path = str(name).replace('\\', '/')
    for marker in ('/assets/', '/temp/'):
        if marker in path:
            return marker + path.split(marker, 1)[1]
    return path


@lru_cache(maxsize=4)
def _asset_inventory(path, mtime, size):
    assets = json.loads(path.read_bytes())['usd_assets']
    return {_asset_key(name): record for name, record in assets.items()}


def archived_assets(path):
    if not path:
        return {}
    path = Path(path)
    stat = path.stat()
    return _asset_inventory(path.resolve(), stat.st_mtime_ns, stat.st_size)


def _modal_dims_for_shape(body, shape, dims):
    """Convert Cartesian SI bounds to the body's modal coordinate convention."""
    if shape == 'fixed_wall':
        return (dims[0], dims[2], dims[1]), None  # width, height above bench, gauge
    if shape == 'solid_sphere':
        r = body.get('primitive_radius_m')
        rad = float(r) if (_is_finite_number(r) and r > 0) else min(dims) / 2.0
        return (rad, rad, rad), rad
    if shape == 'solid_cylinder':
        if (_is_finite_number(body.get('primitive_radius_m')) and body['primitive_radius_m'] > 0
                and _is_finite_number(body.get('primitive_height_m')) and body['primitive_height_m'] > 0):
            rad = float(body['primitive_radius_m'])
            h = float(body['primitive_height_m'])
            return (rad, h, rad), rad
        # Infer cylinder axis from which two Cartesian extents are closest (circular cross-section).
        dx, dy, dz = dims
        d_xy, d_yz, d_xz = abs(dx - dy), abs(dy - dz), abs(dx - dz)
        if d_xy <= d_yz and d_xy <= d_xz:
            rad, h = min(dx, dy) / 2.0, dz
        elif d_yz <= d_xz:
            rad, h = min(dy, dz) / 2.0, dx
        else:
            rad, h = min(dx, dz) / 2.0, dy
        return (rad, h, rad), rad
    return dims, None


def scene_bodies(scene, directory, asset_root=None, assets=None):
    """Body envelope axes are Cartesian SI extents, including spawn scale."""
    bodies = {}
    for key, cfg in scene.items():
        if key in {'robot', 'light', 'camera_scene'} or not isinstance(cfg, dict):
            continue
        spawn = cfg.get('spawn')
        if not isinstance(spawn, dict):
            continue
        source = spawn.get('usd_path')
        asset = _local_asset(source, directory, asset_root) if source else None
        info = dict(read_asset(asset)) if asset else {}
        archived = (assets or {}).get(_asset_key(source), {})
        # Fill from archive if local asset is absent OR unreadable binary USD (e.g. without pxr).
        if archived and (not asset or info.get('basis') in ('binary_usd', 'unreadable_usd')):
            unit = archived.get('meters_per_unit', 1.0)
            kg = archived.get('kilograms_per_unit', 1.0)
            arch_info = {k: archived[k] for k in ('dims_m', 'mass_kg', 'materials', 'density_kg_m3', 'bound_parts') if k in archived}
            arch_info['basis'] = 'archived_usda' if archived.get('format') == 'usda' else 'binary_usd'
            if 'kinematic_enabled' in archived:
                arch_info['kinematic'] = archived['kinematic_enabled']
            if 'diagonal_inertia' in archived:
                arch_info['inertia_kg_m2'] = tuple(x * kg * (unit ** 2) for x in archived['diagonal_inertia'])
            for part in archived.get('shapes', ()):
                pdims = part.get('dims_m')
                if pdims:
                    for prop, value in component_geometry(part['name'], pdims).items():
                        arch_info.setdefault(prop, value)
                if pdims and part['name'].lower() in {'floor', 'base', 'bottom'} and 0 < pdims[2] < min(pdims[:2]):
                    arch_info.setdefault('floor_dims_m', tuple(pdims))
            arch_info['primitives'] = tuple(p['type'] for p in archived.get('shapes', ()))
            for k, v in arch_info.items():
                info.setdefault(k, v)
            if info.get('basis') in ('binary_usd', 'unreadable_usd') and arch_info.get('dims_m'):
                info['basis'] = arch_info['basis']
        if source:
            info['asset'] = str(source)
            info.setdefault('basis', 'missing_asset')
        mass = spawn.get('mass_props') or {}
        rigid = spawn.get('rigid_props') or {}
        dims = spawn.get('size') or info.get('dims_m')
        radius = spawn.get('radius')
        height = spawn.get('height')
        primitives = info.get('primitives', ())
        shape = 'solid_block'
        if radius and not source:
            dims = (2.0 * radius, 2.0 * radius, height or 2.0 * radius)
            shape = 'solid_cylinder' if height else 'solid_sphere'
        elif primitives == ('Sphere',):
            shape = 'solid_sphere'
        elif primitives == ('Cylinder',):
            shape = 'solid_cylinder'
        scale = spawn.get('scale') or (1.0, 1.0, 1.0)
        if 'bound_parts' in info:
            parts = []
            for part in info['bound_parts']:
                ends = np.asarray(part['bounds_m'])*scale
                lo, hi = ends.min(axis=0), ends.max(axis=0)
                parts.append(dict(part, bounds_m=(tuple(lo), tuple(hi)), dims_m=tuple(hi-lo)))
            info['bound_parts'] = tuple(parts)
        if 'rail_bounds_m' in info:
            info['rail_bounds_m'] = tuple(
                tuple(zip(*(sorted((a * s, b * s)) for a, b, s in zip(lo, hi, scale))))
                for lo, hi in info['rail_bounds_m']
            )
        for prop in ('floor_dims_m', 'shaft_dims_m', 'runner_dims_m', 'panel_dims_m', 'track_dims_m', 'spring_dims_m', 'beam_dims_m', 'journal_dims_m'):
            if prop in info:
                info[prop] = tuple(v * abs(s) for v, s in zip(info[prop], scale))
        if 'primitive_radius_m' in info and len(scale) == 3:
            s_vec = np.array([abs(float(s)) for s in scale], dtype=np.float64)
            pkind = info.get('primitive_kind')
            if pkind == 'Sphere' and 'primitive_lin' in info and 'primitive_base_radius_m' in info:
                lin_s = np.diag(s_vec) @ np.asarray(info['primitive_lin'], dtype=np.float64).reshape(3, 3)
                svals = np.linalg.svd(lin_s, compute_uv=False)
                r_eq = float(info['primitive_base_radius_m']) * (float(svals[0] * svals[1] * svals[2]) ** (1.0 / 3.0))
                info['primitive_radius_m'] = r_eq
                info['primitive_volume_m3'] = float((4.0 / 3.0) * math.pi * (r_eq ** 3))
            elif pkind in ('Cylinder', 'Capsule', 'Cone') and 'primitive_axis_vec' in info and 'primitive_rad_vecs' in info:
                r_base = float(info['primitive_base_radius_m'])
                h_base = float(info['primitive_base_height_m'])
                ax_norm = float(np.linalg.norm(s_vec * np.asarray(info['primitive_axis_vec'], dtype=np.float64)))
                r0 = r_base * float(np.linalg.norm(s_vec * np.asarray(info['primitive_rad_vecs'][0], dtype=np.float64)))
                r1 = r_base * float(np.linalg.norm(s_vec * np.asarray(info['primitive_rad_vecs'][1], dtype=np.float64)))
                h_cyl = h_base * ax_norm
                info['primitive_radius_m'] = float(math.sqrt(r0 * r1))
                info['primitive_height_m'] = float((h_base + (2.0 * r_base if pkind == 'Capsule' else 0.0)) * ax_norm)
                if 'primitive_lin' in info:
                    lin_s = np.diag(s_vec) @ np.asarray(info['primitive_lin'], dtype=np.float64).reshape(3, 3)
                    det_abs = abs(float(np.linalg.det(lin_s)))
                    if pkind == 'Cylinder':
                        local_vol = math.pi * (r_base ** 2) * h_base
                    elif pkind == 'Cone':
                        local_vol = (math.pi / 3.0) * (r_base ** 2) * h_base
                    else:
                        local_vol = math.pi * (r_base ** 2) * h_base + (4.0 / 3.0) * math.pi * (r_base ** 3)
                    info['primitive_volume_m3'] = float(local_vol * det_abs)
                elif pkind == 'Cylinder':
                    info['primitive_volume_m3'] = float(math.pi * r0 * r1 * h_cyl)
                elif pkind == 'Cone':
                    info['primitive_volume_m3'] = float((math.pi / 3.0) * r0 * r1 * h_cyl)
                else:
                    info['primitive_volume_m3'] = float(math.pi * r0 * r1 * h_cyl + (4.0 / 3.0) * math.pi * ((r0 * r1) ** 1.5))
            else:
                if shape == 'solid_sphere':
                    s_eq = float(s_vec[0] * s_vec[1] * s_vec[2]) ** (1.0 / 3.0)
                    info['primitive_radius_m'] = float(info['primitive_radius_m']) * s_eq
                else:
                    ax = info.get('primitive_axis', 'Z')
                    ax_i = 'XYZ'.index(ax) if ax in 'XYZ' else 2
                    rad_axes = [i for i in range(3) if i != ax_i]
                    info['primitive_radius_m'] = float(info['primitive_radius_m']) * min(float(s_vec[i]) for i in rad_axes)
                    if 'primitive_height_m' in info:
                        info['primitive_height_m'] = float(info['primitive_height_m']) * float(s_vec[ax_i])
        if dims and len(dims) == len(scale) == 3:
            scaled = tuple(float(v) * abs(float(s)) for v, s in zip(dims, scale))
            if all(math.isfinite(x) and x > 0 for x in scaled):
                info.update(dims_m=scaled, shape=shape)
                if not source or spawn.get('size'):
                    info['basis'] = 'config'
            else:
                # Discard stale/flat pre-scale dimensions so volumetric consumers never hit KeyError('shape').
                info.pop('dims_m', None)
                info.pop('shape', None)
                if all(math.isfinite(x) and x >= 0 for x in scaled) and sum(x > 0 for x in scaled) == 2:
                    info['planar_dims_m'] = scaled
        elif 'dims_m' in info and 'shape' not in info:
            info.pop('dims_m', None)
        for field, value in (('mass_kg', mass.get('mass')), ('density_kg_m3', mass.get('density')),
                             ('kinematic', rigid.get('kinematic_enabled'))):
            if value is not None:
                info[field] = value
        if 'rigid_body_enabled' in rigid and rigid['rigid_body_enabled'] is not None:
            info['static'] = not bool(rigid['rigid_body_enabled'])
        if 'dims_m' not in info and info.get('mass_kg') and info.get('inertia_kg_m2'):
            inertia = info['inertia_kg_m2']
            squares = [6.0 * (sum(inertia) - 2.0 * v) / info['mass_kg'] for v in inertia]
            if all(math.isfinite(v) and v > 0 for v in squares):
                info.update(dims_m=tuple(math.sqrt(v) for v in squares),
                            shape='solid_block', basis='inertia_equivalent_box')
        names = info.get('materials', ())
        ordered_inferred = []
        for mat_raw in names:
            m_res = material_name(mat_raw)
            if m_res and m_res not in ordered_inferred:
                ordered_inferred.append(m_res)
        explicit = None
        for raw_src in (spawn.get('material'), cfg.get('material'),
                        spawn.get('semantic_tags'), spawn.get('visual_material_path')):
            if raw_src:
                cand = material_name(raw_src)
                if cand:
                    explicit = cand
                    break
        if explicit or len(ordered_inferred) == 1:
            info['material'] = explicit or ordered_inferred[0]
        elif len(ordered_inferred) > 1:
            info['panel_materials'] = tuple(ordered_inferred)
        if info:
            init_state = cfg.get('init_state') or {}
            position = init_state.get('pos')
            if position is not None and len(position) == 3:
                info['center_m'] = tuple(map(float, position))
            rot = init_state.get('rot')
            if rot is not None and len(rot) == 4 and all(_is_finite_number(q) for q in rot):
                info['rot_wxyz'] = tuple(map(float, rot))
            info.setdefault('basis', 'config_without_bounds')
            raw_prim_path = str(cfg.get('prim_path') or key)
            info['prim_path'] = raw_prim_path
            info['prim'] = raw_prim_path.split('/')[-1]
            bodies[key] = info
    return bodies


_PRIMARY = ('specimen', 'block', 'peg', 'bulb', 'drawer', 'hinge', 'plug', 'button', 'mechanism', 'tool', 'knife')
_SECONDARY = ('support', 'socket', 'fixture', 'board', 'guide_left', 'table')


def contact_pair_names(bodies):
    primary = next((k for k in _PRIMARY if k in bodies), None)
    # Prefer an explicit mating socket/receiver prim (e.g., TightSocket on key "mechanism") over a generic fixture.
    secondary = None
    for k, info in bodies.items():
        if k == primary:
            continue
        prim_l = str(info.get('prim', '')).lower()
        if k == 'socket' or 'socket' in prim_l or 'receiver' in prim_l:
            secondary = k
            break
    if secondary is None and 'table' in bodies and {'guide_left', 'guide_right'} & bodies.keys() and 'support' not in bodies:
        secondary = 'table'
    if secondary is None:
        secondary = next((k for k in _SECONDARY if k in bodies and k != primary), None)
    return (primary, secondary)


def _prefix_compatible(prefix_segs, body):
    """Verify selector segments preceding the body name are wildcard or match the body's prim_path."""
    if not prefix_segs:
        return True
    prim_path = str(body.get('prim_path') or '').strip('/').lower()
    path_segs = [s for s in prim_path.split('/') if s][:-1] if '/' in prim_path else []
    non_wild = [s for s in prefix_segs if s != '*']
    if not non_wild:
        return True
    if not path_segs:
        return False
    # Check ordered wildcard match against known parent path segments.
    return fnmatchcase('/'.join(path_segs), '/'.join(prefix_segs))


def _classify_body_selectors(entries, name, bodies):
    """Partition contact selectors into whole-body matches vs direct child-collider matches."""
    body = bodies[name]
    prim = body['prim'].lower()
    cands = (prim, name.lower(), 'audio' + name.lower(), 'push' + name.lower())
    body_matches = []
    child_matches = []
    for selector, props in entries.items():
        if not isinstance(props, dict):
            continue
        raw_segs = [tok for tok in selector.strip('/').split('/') if tok]
        segs = [tok.lower() for tok in raw_segs]
        if not segs:
            continue
        # Body-wide: terminal segment matches body (e.g. */AudioSupport, */Audio*, */Fracture*),
        # OR penultimate segment matches body with trailing wildcard (e.g. */AudioSupport/*).
        # Child-collider: direct child (*/Body/Child) or nested child subtree (*/Body/Child/* or */Body/*/*).
        if segs[-1] != '*' and any(fnmatchcase(c, segs[-1]) for c in cands) and _prefix_compatible(segs[:-1], body):
            body_matches.append((selector, props))
        elif (len(segs) >= 2 and segs[-1] == '*' and segs[-2] != '*'
              and any(fnmatchcase(c, segs[-2]) for c in cands) and _prefix_compatible(segs[:-2], body)):
            body_matches.append((selector, props))
        elif (len(segs) >= 2 and segs[-1] != '*' and segs[-2] != '*'
              and any(fnmatchcase(c, segs[-2]) for c in cands) and _prefix_compatible(segs[:-2], body)):
            child_matches.append((raw_segs[-1], selector, props))
        elif (len(segs) >= 3 and segs[-1] == '*' and segs[-3] != '*'
              and any(fnmatchcase(c, segs[-3]) for c in cands) and _prefix_compatible(segs[:-3], body)):
            child_matches.append((raw_segs[-2], selector, props))
    body_matches.sort(key=lambda item: (item[0].endswith('/*'), -item[1].get('priority', 0), item[0]))
    child_matches.sort(key=lambda item: (-item[2].get('priority', 0), item[1]))
    return body_matches, child_matches


def contact_parameters(entries, names, bodies, *, receiver_children=()):
    """Select receiver surface properties, filling missing fields from the tool.
    Body-wide selectors take precedence over unqualified child-collider selectors;
    child values are used when unanimous across child colliders of that body.
    """
    result = {}
    for name in reversed(names):
        if not name or name not in bodies:
            continue
        body_matches, child_matches = _classify_body_selectors(entries, name, bodies)
        if name == names[-1] and receiver_children:
            selected = [item for item in child_matches if item[0].lower() in receiver_children]
            if selected:
                child_matches = selected
        for prop, field in [('kd', 'contact_kd'), ('mu', 'contact_mu'), ('mu_rolling', 'rolling_friction_m')]:
            if field in result:
                continue
            b_vals = [float(props[prop]) for _, props in body_matches if _is_finite_number(props.get(prop))]
            if b_vals:
                result[field] = b_vals[0]
                continue
            c_vals = [float(props[prop]) for _, _, props in child_matches if _is_finite_number(props.get(prop))]
            if c_vals and all(math.isclose(v, c_vals[0], rel_tol=1e-9, abs_tol=1e-12) for v in c_vals):
                result[field] = c_vals[0]
    return result


def seam_panels(body):
    """Two load-bearing panel meshes in material-binding order, in support coordinates."""
    panels = []
    for part in body.get('bound_parts', ()):
        mat = material_name(part.get('material'))
        if mat and part.get('bounds_m') and all(old[0] != mat for old in panels):
            panels.append((mat, np.asarray(part['bounds_m'], dtype=float)))
    return panels[:2]


def seam_fraction(body, channels, world_points):
    panels = seam_panels(body)
    names = [mat for mat, _ in panels] or body.get('panel_materials', ())
    loads = {material_name(key[:-len('_plate_load_n')]): np.maximum(0., channels[key])
             for key in channels if key.endswith('_plate_load_n')}
    fraction = None
    if len(panels) == 2:
        lo, hi = (bounds for _, bounds in panels)
        direction = hi.mean(axis=0)-lo.mean(axis=0)
        direction[2] = 0
        norm = np.linalg.norm(direction)
        if norm:
            direction /= norm
            edge = .5*(np.where(direction >= 0, lo[1], lo[0]) +
                       np.where(direction >= 0, hi[0], hi[1]))
            points = channels.get('contact_point_support_m')
            world_points = channels.get('contact_point_world_m', world_points)
            if points is None and world_points is not None:
                from scipy.spatial.transform import Rotation
                origin = body.get('center_m', (0., 0., 0.))
                q = np.roll(body.get('rot_wxyz', (1., 0., 0., 0.)), -1)
                state = channels.get('support_state')
                if state is not None and state.ndim == 2 and state.shape[1] >= 7:
                    origin = state[:, :3]
                    recorded = state[:, 3:7]  # pose packets store XYZW
                    q = np.where(np.linalg.norm(recorded, axis=1)[:, None] > 0, recorded, q)
                points = Rotation.from_quat(q).inv().apply(world_points-origin)
            if points is not None:
                fraction = ((points-edge) @ direction >= 0.).astype(float)
    if len(names) >= 2 and all(m in loads for m in names[:2]):
        a, b = (loads[m] for m in names[:2])
        fraction = np.divide(b, a+b, out=(np.zeros_like(b) if fraction is None else fraction), where=a+b > 0)
    return fraction


def _seam_panel_interfaces(entries, support_name, bodies):
    """Extract ordered per-panel (material, mu, kd) interfaces for a multi-material support."""
    if not support_name or support_name not in bodies:
        return (), (), ()
    body = bodies[support_name]
    panel_mats = list(body.get('panel_materials') or ())
    if len(panel_mats) < 2:
        return (), (), ()
    _, child_matches = _classify_body_selectors(entries, support_name, bodies)
    bound_parts = body.get('bound_parts') or ()
    part_to_mat = {
        str(bp.get('name', '')).lower(): material_name(bp.get('material'))
        for bp in bound_parts if bp.get('name') and bp.get('material')
    }
    # Map each resolved panel material to its highest-priority matching child selector (supporting globs).
    mat_props: dict[str, dict] = {}
    for child_seg, _, props in child_matches:
        pat = child_seg.lower()
        matched_mats = []
        if pat in part_to_mat:
            matched_mats.append(part_to_mat[pat])
        elif any(ch in pat for ch in '*?['):
            for pname, pmat in part_to_mat.items():
                if fnmatchcase(pname, pat) and pmat not in matched_mats:
                    matched_mats.append(pmat)
        if not matched_mats:
            cmat = material_name(child_seg)
            if cmat:
                matched_mats.append(cmat)
        for cmat in matched_mats:
            if cmat and cmat not in mat_props:
                mat_props[cmat] = props
    if bound_parts:
        bp_order = []
        for bp in bound_parts:
            bm = material_name(bp.get('material'))
            if bm and bm not in bp_order:
                bp_order.append(bm)
        if len(bp_order) >= 2:
            panel_mats = bp_order
    mus = []
    kds = []
    for pm in panel_mats:
        pr = mat_props.get(pm, {})
        mus.append(float(pr['mu']) if _is_finite_number(pr.get('mu')) else resolve_si_material(pm).mu_dynamic)
        kds.append(float(pr['kd']) if _is_finite_number(pr.get('kd')) else None)
    return tuple(panel_mats), tuple(mus), tuple(kds)


def funnel_head(bodies):
    """Gravitational head from the funnel lip to the receiver rim in metres."""
    panels = [v for k, v in bodies.items() if k.startswith('funnel_') and v.get('dims_m') and v.get('center_m')]
    cup = bodies.get('support', {})
    if panels and cup.get('center_m') and cup.get('dims_m'):
        def _world_z_top(body):
            cx, cy, cz = body['center_m']
            dx, dy, dz = body['dims_m']
            hx, hy, hz = dx / 2.0, dy / 2.0, dz / 2.0
            rot = body.get('rot_wxyz')
            if rot is not None:
                w, x, y, z = rot
                norm = math.sqrt(w * w + x * x + y * y + z * z)
                if norm > 0:
                    rmat = Rotation.from_quat([x / norm, y / norm, z / norm, w / norm]).as_matrix()
                    half_z = abs(rmat[2, 0]) * hx + abs(rmat[2, 1]) * hy + abs(rmat[2, 2]) * hz
                    return cz + half_z
            return cz + hz

        lip = max(_world_z_top(v) for v in panels)
        rim = _world_z_top(cup)
        return max(0.0, lip - rim)
    return None


def bearing_radius(body, mass, bearing):
    dims = body.get("journal_dims_m")
    if dims:
        minor, middle, _ = sorted(dims)
        return math.sqrt(minor * middle) / 2.0
    return (3.0 * mass / (4.0 * math.pi * bearing.density_kg_m3)) ** (1.0 / 3.0)


def _infer_solid_mass_kg(body, dims, shape, mat_hint, fallback_mat):
    """Infer mass from density * primitive volume without ever using liquid density for solid bodies."""
    if _is_finite_number(body.get('density_kg_m3')) and body['density_kg_m3'] > 0:
        density = float(body['density_kg_m3'])
    else:
        chosen = None
        for cand in (body.get('material'), mat_hint, fallback_mat):
            if cand:
                try:
                    prior = resolve_si_material(cand)
                    if not prior.is_liquid:
                        chosen = prior
                        break
                except KeyError:
                    continue
        if chosen is None:
            chosen = resolve_si_material('steel')
        density = chosen.density_kg_m3
    if _is_finite_number(body.get('primitive_volume_m3')) and body['primitive_volume_m3'] > 0:
        return density * float(body['primitive_volume_m3'])
    fraction = {'solid_sphere': math.pi / 6.0, 'solid_cylinder': math.pi / 4.0}.get(shape, 1.0)
    return density * math.prod(dims) * fraction


def apply_scene_geometry(obs, bodies, entries, hints):
    obs.scene_bodies = bodies
    obs.contact_materials = entries
    names = contact_pair_names(bodies)
    active_children = ("nut", "thread") if obs.joint_submode == "screw_thread" else ()
    for field, value in contact_parameters(entries, names, bodies, receiver_children=active_children).items():
        setattr(obs, field, value)
    a, b = (bodies.get(name, {}) for name in names)
    solid = obs.mechanism_kind in {
        'planar_guided_slide', 'solid_block_slide_impact',
        'solid_sphere_roll_collide', 'curved_track_roll', 'heavy_disc_precession',
    }
    fluid = obs.mechanism_kind == 'fluid_basin_stir'
    granular = obs.mechanism_kind == 'granular_flow'
    if granular:
        # A scene can contain a source cup and hundreds of separate DEM colliders.
        particles = [
            body for name, body in sorted(bodies.items())
            if re.fullmatch(r'(?:bead|heap|scoop|rake)_\d+', name)
            and body.get('shape') == 'solid_sphere' and body.get('dims_m')
        ]
        if particles:
            particle = particles[0]
            r_col = min(particle['dims_m']) / 2.0
            obs.sim_grain_radius_m = r_col
            if particle.get('mass_kg') is not None:
                obs.sim_grain_mass_kg = particle['mass_kg']
            obs.grain_radius_m = r_col
            if particle.get('mass_kg') is not None:
                obs.grain_mass_kg = particle['mass_kg']
    if fluid:
        if hints.get('liquid'):
            obs.primary_material = resolve_si_material(hints['liquid']).name
    initial_receiver = obs.secondary_material
    if names[1] == 'table' and 'guide_left' in bodies:
        hints = dict(hints, receiver=b.get('material') or obs.table_material or 'wood_medium')

    # Choose active vessel body cleanly by submode before assigning vessel dimensions/thickness.
    active_vessel = a if (fluid and obs.fluid_submode == 'slosh' and a.get('dims_m')) else b

    for prefix, body in [('primary', a), ('secondary', b)]:
        first = prefix == 'primary'
        dims = body.get('dims_m')
        # The loaded plate of a composite tool bends independently of its grip.
        if first and obs.slide_submode == 'spatula':
            blade = next((p for p in body.get('bound_parts', ())
                          if p['name'].casefold() == 'blade' and p.get('dims_m')), None)
            plate_dims = blade['dims_m'] if blade else body.get('blade_dims_m')
            if plate_dims:
                dims = tuple(sorted(plate_dims, reverse=True))
        basis = body.get('basis', 'no_body_evidence')
        if not getattr(obs, prefix + '_geometry_basis'):
            setattr(obs, prefix + '_geometry_basis', basis)
        if dims:
            setattr(obs, 'specimen_dims_m' if first else 'support_dims_m', dims)
            setattr(obs, 'char_length_m' if first else 'target_char_length_m', max(dims))
            if not first:
                obs.support_length_m = max(dims[:2])
        shape = body.get('shape', 'solid_block')
        if body.get('mass_kg'):
            setattr(obs, 'mass_kg' if first else 'target_mass_kg', body['mass_kg'])
        elif dims and (
            body.get('basis') == 'config'
            or (_is_finite_number(body.get('density_kg_m3')) and body['density_kg_m3'] > 0
                and body.get('primitives') in (('Cube',), ('Sphere',), ('Cylinder',)))
        ):
            # A single solid primitive collider without a mass override has a finite
            # elastic inertia even when its rigid pose is prescribed.
            mat_hint = hints.get('source' if first else 'receiver')
            fallback_mat = getattr(obs, prefix + '_material')
            setattr(obs, 'mass_kg' if first else 'target_mass_kg',
                    _infer_solid_mass_kg(body, dims, shape, mat_hint, fallback_mat))
        fixed = body.get('static', False) or body.get('kinematic', False)
        if 'static' in body or 'kinematic' in body:
            setattr(obs, prefix + '_is_static', bool(fixed))
        if solid or obs.mechanism_kind == 'joint_lugre_and_seal':
            mat = body.get('material') or hints.get('source' if first else 'receiver')
            if first and obs.slide_submode in {'brush_sweep', 'abrasive', 'soft_wipe'}:
                mat = obs.primary_material  # The bristles/pad are the active surface.
            if mat:
                setattr(obs, prefix + '_material', mat)
                if not first and obs.mechanism_kind == 'planar_guided_slide':
                    obs.slide_surface_material = mat
            if dims and getattr(obs, prefix + '_geometry_basis') != 'collider_floor':
                eff_shape = shape
                if first and obs.slide_submode == 'spatula' and min(dims[:2]) > 4*dims[2]:
                    eff_shape = 'flat_plate'
                if eff_shape == 'solid_block' and not first and dims[2] < min(dims[:2]) / 4.0:
                    eff_shape = 'flat_plate'
                modal_dims, shape_rad = _modal_dims_for_shape(body, eff_shape, dims)
                if eff_shape == 'solid_sphere' and first:
                    obs.rolling_radius_m = modal_dims[0]
                setattr(obs, prefix + '_shape', eff_shape)
                setattr(obs, prefix + '_dims_m', modal_dims)
                if first and obs.mechanism_kind == 'planar_guided_slide' and obs.slide_submode in {'spatula', 'stylus', 'ridged_scrape'}:
                    # The rounded contact edge is bounded by the blade gauge.
                    obs.primary_radius_m = min(dims) / 2.0
                if shape_rad is not None:
                    setattr(obs, prefix + '_radius_m', shape_rad)

    # Preserve dual-panel seam materials & per-panel contact parameters when support has multiple panels.
    if solid and names[1]:
        pmats, pmus, pkds = _seam_panel_interfaces(entries, names[1], bodies)
        if len(pmats) >= 2:
            obs.seam_panel_materials = pmats
            obs.seam_panel_mu = pmus
            obs.seam_panel_kd = pkds
            obs.secondary_material = pmats[0]
            if obs.mechanism_kind == 'planar_guided_slide':
                obs.slide_surface_material = pmats[0]
            if pmus:
                obs.contact_mu = pmus[0]
            if pkds and pkds[0] is not None and obs.contact_kd is None:
                obs.contact_kd = pkds[0]

    # Assign vessel dimensions and floor thickness from the chosen active vessel consistently.
    if (fluid or granular) and active_vessel.get('dims_m'):
        vdims = active_vessel['dims_m']
        obs.vessel_radius_m = min(vdims[:2]) / 2.0
        obs.vessel_height_m = vdims[2]
        if active_vessel.get('floor_dims_m'):
            obs.vessel_floor_thickness_m = active_vessel['floor_dims_m'][2]

    if obs.bowl_curvature_m is not None and b.get('dims_m'):
        depth = b['dims_m'][2]
        density = resolve_si_material(obs.secondary_material).density_kg_m3
        radius = obs.bowl_curvature_m
        if not all(isinstance(x, (int, float)) and math.isfinite(x) and x > 0
                   for x in (radius, depth, density, obs.target_mass_kg)) or depth > 2*radius:
            raise ValueError("Invalid spherical cap radius, depth, density or mass")
        rim = math.sqrt(depth*(2*radius-depth))
        if rim == 0:
            raise ValueError("Closed sphere has no bowl aperture")
        # A spherical cap of depth h has surface area 2*pi*R*h.
        gauge = min(depth, obs.target_mass_kg/(density*2*math.pi*obs.bowl_curvature_m*depth))
        obs.secondary_shape = 'thin_bowl_shell'
        obs.secondary_radius_m = obs.bowl_curvature_m
        obs.secondary_dims_m = (rim, depth, gauge)
    source_mat = a.get('material') or hints.get('source')
    receiver_mat = b.get('material') or hints.get('receiver')
    if obs.joint_submode == "screw_thread":
        # The screw cap and bulb envelope share a contact port, but have
        # different radiating materials. USD can list both in one assembly.
        for key, body in zip(names, (a, b)):
            matches = {
                material_name(n) for n in body.get("materials", ())
                if key and key.casefold() in n.casefold()
            } - {None}
            if len(matches) == 1:
                if body is a:
                    source_mat = matches.pop()
                else:
                    receiver_mat = matches.pop()
        if receiver_mat:
            obs.secondary_material = receiver_mat
        # An insert and its housing may have different material bindings.
        # The largest bound part carries the bulk of the fixture's vibration.
        parts = [part for part in b.get("bound_parts", ()) if part.get("dims_m")
                 and material_name(part.get("material"))]
        if parts:
            housing = max(parts, key=lambda part: math.prod(part["dims_m"]))
            receiver_mat = material_name(housing["material"])
    if obs.joint_submode == 'hinge':
        leaf = next((part for part in a.get('bound_parts', ())
                     if part.get('on_hinge_link', True) and 'door' in part['name'].lower() and material_name(part['material'])
                     and any(k in part['name'].lower() for k in ('panel', 'leaf', 'transparent'))), None)
        # Some archived inventories retain only a fixed matching acrylic panel.
        proxy_dims = a.get('panel_dims_m')
        leaf_mat = next((material_name(m) for m in a.get('materials', ()) if 'acrylic' in m.lower()), None)
        if leaf or (leaf_mat and proxy_dims):
            source_mat = material_name(leaf['material']) if leaf else leaf_mat
            obs.specimen_dims_m = tuple(sorted(leaf['dims_m'] if leaf else proxy_dims, reverse=True))
            obs.primary_material = source_mat
            obs.primary_dims_m = obs.specimen_dims_m
            obs.primary_shape = 'flat_plate'
            obs.mass_kg = resolve_si_material(source_mat).density_kg_m3*math.prod(obs.specimen_dims_m)
    obs.source_body_material = source_mat or ''
    obs.receiver_body_material = receiver_mat or ''
    if obs.mechanism_kind == 'soft_deform_fracture':
        if receiver_mat:
            obs.secondary_material = receiver_mat
        if a.get('material') and names[0] == 'specimen':
            obs.primary_material = a['material']
    if fluid:
        if obs.fluid_submode == 'slosh':
            obs.secondary_material = source_mat or obs.secondary_material
        else:
            tool_contact = obs.fluid_submode in {'stir', 'wall_stir', 'surface_slap', 'viscous_lift'}
            obs.secondary_material = (source_mat if tool_contact else receiver_mat) or obs.secondary_material
    if fluid and obs.fluid_submode == 'fill':
        fh = funnel_head(bodies)
        if fh is not None:
            obs.jet_fall_m = fh
    if granular and obs.granular_submode != 'water_plunge':
        obs.secondary_material = receiver_mat or obs.secondary_material
    if obs.mechanism_kind == 'solid_sphere_roll_collide' and a.get('shaft_dims_m'):
        length, width, thickness = sorted(a['shaft_dims_m'], reverse=True)
        radius = math.sqrt(width * thickness) / 2.0
        obs.primary_shape = 'solid_cylinder'
        obs.primary_dims_m = (radius, length, radius)
        obs.primary_radius_m = obs.rolling_radius_m = radius
    if obs.joint_submode == 'wood_drawer' and a.get('runner_dims_m'):
        length, width, depth = sorted(a['runner_dims_m'], reverse=True)
        obs.secondary_dims_m = (length, width, depth)
        obs.secondary_shape = 'flat_plate'
        obs.secondary_geometry_basis = a['basis']
        obs.support_length_m = length
    target = bodies.get('target', {})
    if obs.mechanism_kind == 'solid_sphere_roll_collide' and target.get('dims_m'):
        obs.separate_slide_surface = True
        obs.slide_dims_m = b.get('dims_m')
        obs.slide_surface_material = b.get('material') or hints.get('receiver') or obs.secondary_material
        t_dims = target['dims_m']
        t_shape = target.get('shape', 'solid_block')
        t_modal, t_rad = _modal_dims_for_shape(target, t_shape, t_dims)
        obs.secondary_shape = t_shape
        obs.secondary_dims_m = t_modal
        obs.secondary_radius_m = t_rad
        obs.target_char_length_m = max(t_dims)
        obs.secondary_material = target.get('material') or hints.get('target') or initial_receiver
        obs.target_mass_kg = (
            target.get('mass_kg')
            or _infer_solid_mass_kg(target, t_dims, t_shape, hints.get('target'), obs.secondary_material)
        )
        obs.secondary_is_static = bool(target.get('kinematic') or target.get('static'))
        obs.secondary_geometry_basis = target['basis']
        target_params = contact_parameters(entries, (names[0], 'target'), bodies)
        if 'contact_kd' in target_params:
            for event in obs.events:
                if event.event_role == 'target_hit':
                    event.contact_kd = target_params['contact_kd']
    if bodies.get('table', {}).get('dims_m'):
        obs.table_dims_m = bodies['table']['dims_m']
    return obs
