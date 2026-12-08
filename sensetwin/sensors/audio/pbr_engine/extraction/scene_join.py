"""Authored geometry, document and contact parameter join."""
from __future__ import annotations

import json
from ..evidence.assets import archived_assets, scene_bodies
from ..evidence.materials import config_document, tabletop_material_name
from ..evidence.selectors import contact_pair_names, contact_parameters
from ..evidence.bodies import rail_fixture_fields, rigid_fields
from pathlib import Path
from typing import Any

from .regex import _MM_COLLIDER_RE
from .evidence_paths import _default_asset_root, _extract_usda_span_m
from .materials import _deep_merge_contact_materials


def _stage_geometry(ctx):
    """Join authored body geometry and materials."""
    ctx.contact_kd: float | None = None
    ctx.contact_mu: float = 0.35
    ctx.mass_kg: float = 0.10
    ctx.target_mass_kg: float = 0.065
    ctx.source_density_kg_m3 = None
    ctx.spec_radius_m: float | None = None
    ctx.support_length_m: float = 0.350
    ctx.curved_arc_m: float | None = None
    ctx.table_length_m: float = 1.000
    ctx.vessel_r_m: float = 0.036
    ctx.vessel_h_m: float = 0.120
    ctx.vessel_floor_h_m: float = 0.003
    ctx.box_dims_m: tuple[float, float, float] = (0.18, 0.14, 0.10)
    ctx.specimen_dims = ctx.support_dims = ctx.table_dims = None
    ctx.table_material = ""
    ctx.mount_damping_ns_m = None
    ctx.lid_thickness = 0.0045
    ctx.is_open_vessel = False
    ctx.has_curved_usda_ramp = False
    ctx.scene_keys: set[str] = set()
    ctx.cfg_doc: dict[str, Any] = {}
    ctx.bodies = {}
    ctx.hints = ctx.row.get("material_hints") or {}
    def read_contact_materials(entries_dict):
        if not isinstance(entries_dict, dict):
            return
        for key, props in sorted(entries_dict.items()):
            if not isinstance(props, dict):
                continue
            kd, mu = ctx._finite_num(props.get("kd")), ctx._finite_num(props.get("mu"))
            if "mount" in key.lower():
                if kd is not None:
                    ctx.mount_damping_ns_m = kd
            elif "support" in key.lower() and not ctx.bodies:
                if kd is not None:
                    ctx.contact_kd = kd
                if mu is not None:
                    ctx.contact_mu = mu
    ctx.read_contact_materials = read_contact_materials


def _stage_documents(ctx):
    """Read protocol, spec and variant documents."""
    config_path = ctx.ev_files.get("config_json")
    _read_scene_bodies(ctx, config_path)
    _read_protocols(ctx)
    _apply_protocol_fields(ctx)


def _read_scene_bodies(ctx, config_path):
    if config_path:
        ctx.cfg_doc = config_document(config_path)
    root = ctx.resources.get("asset_root")
    if root is None:
        root = _default_asset_root(ctx.canonical_root)
    ctx.sc = {}
    for path in (config_path, ctx.ev_files.get("scene_template_config")):
        if path:
            ctx.sc = (ctx.cfg_doc if path == config_path
                      else config_document(path)).get("scene") or {}
            ctx.scene_keys.update(ctx.sc)
            ctx.bodies = scene_bodies(
                ctx.sc, path.parent, root,
                archived_assets(ctx.resources.get("physics_ground_truth")))
            if ctx.bodies:
                break
    if ctx.bodies:
        _apply_scene_spawns(ctx)


def _apply_scene_spawns(ctx):
    ctx.has_curved_usda_ramp = bool(
        ctx.bodies.get("support", {}).get("track_dims_m"))
    sp_spec = (ctx.sc.get("specimen", {}).get("spawn", {})
               if isinstance(ctx.sc.get("specimen"), dict) else {})
    if isinstance(sp_spec, dict):
        if isinstance(sp_spec.get("size"), list) and len(sp_spec["size"]) == 3:
            ctx.specimen_dims = tuple(map(float, sp_spec["size"]))
        mp = sp_spec.get("mass_props", {})
        if isinstance(mp, dict) and ctx._finite_num(mp.get("mass")) is not None:
            ctx.mass_kg = float(mp["mass"])
        if ctx._finite_num(sp_spec.get("radius")) is not None:
            ctx.spec_radius_m = float(sp_spec["radius"])
    sp_supp = (ctx.sc.get("support", {}).get("spawn", {})
               if isinstance(ctx.sc.get("support"), dict) else {})
    if isinstance(sp_supp, dict):
        if isinstance(sp_supp.get("size"), list) and len(sp_supp["size"]) >= 2:
            ctx.support_length_m = float(max(sp_supp["size"][:2]))
            if len(sp_supp["size"]) >= 3:
                ctx.support_dims = tuple(map(float, sp_supp["size"][:3]))
                ctx.box_dims_m = ctx.support_dims
        elif isinstance(sp_supp.get("usd_path"), str):
            arc_m = _extract_usda_span_m(Path(sp_supp["usd_path"]))
            if arc_m is not None:
                ctx.curved_arc_m = arc_m
                ctx.support_length_m = arc_m
                ctx.has_curved_usda_ramp = True
    _apply_table_and_board_spawns(ctx)
    specimen = ctx.bodies.get("specimen", {})
    ctx.support = ctx.bodies.get("support", {})
    ctx.specimen_dims = specimen.get("dims_m") or ctx.specimen_dims
    ctx.support_dims = ctx.support.get("dims_m") or ctx.support_dims
    ctx.mass_kg = specimen.get("mass_kg", ctx.mass_kg)
    if ctx.support_dims and ctx.curved_arc_m is None:
        ctx.support_length_m = max(ctx.support_dims[:2])


def _apply_table_and_board_spawns(ctx):
    sp_tab = (ctx.sc.get("table", {}).get("spawn", {})
              if isinstance(ctx.sc.get("table"), dict) else {})
    if (isinstance(sp_tab, dict) and isinstance(sp_tab.get("size"), list)
            and len(sp_tab["size"]) >= 2):
        ctx.table_length_m = float(max(sp_tab["size"][:2]))
        if len(sp_tab["size"]) == 3:
            ctx.table_dims = tuple(map(float, sp_tab["size"]))
    sp_brd = (ctx.sc.get("board", {}).get("spawn", {})
              if isinstance(ctx.sc.get("board"), dict) else {})
    if (isinstance(sp_brd, dict) and isinstance(sp_brd.get("size"), list)
            and len(sp_brd["size"]) >= 2):
        ctx.support_length_m = float(max(sp_brd["size"][:2]))


def _read_protocols(ctx):
    ctx.sdoc = {}
    ctx.proto = {}
    if "protocol_json" in ctx.ev_files:
        record = json.loads(
            ctx.ev_files["protocol_json"].read_text(encoding="utf8"))
        ctx.proto = record.get("protocol", record)
    if "spec_json" in ctx.ev_files:
        ctx.sdoc = json.loads(
            ctx.ev_files["spec_json"].read_text(encoding="utf-8"))
        _apply_spec_document(ctx)
    if "variant_json" in ctx.ev_files:
        _apply_variant_document(ctx)


def _apply_spec_document(ctx):
    mount = ctx.sdoc.get("mount", {})
    if (isinstance(mount, dict)
            and ctx._finite_num(mount.get("damping_ns_m")) is not None):
        ctx.mount_damping_ns_m = float(mount["damping_ns_m"])
    table_spec = ctx.sdoc.get("table")
    if (isinstance(table_spec, dict)
            and isinstance(table_spec.get("material"), str)):
        ctx.table_material = tabletop_material_name(table_spec["material"])
    if (isinstance(ctx.sdoc.get("specimen"), dict)
            and ctx._finite_num(ctx.sdoc["specimen"].get("mass_kg")) is not None):
        ctx.mass_kg = float(ctx.sdoc["specimen"]["mass_kg"])
    if (isinstance(ctx.sdoc.get("support"), dict)
            and ctx._finite_num(ctx.sdoc["support"].get("mass_kg")) is not None):
        ctx.target_mass_kg = float(ctx.sdoc["support"]["mass_kg"])


def _apply_variant_document(ctx):
    vj = json.loads(
        ctx.ev_files["variant_json"].read_text(encoding="utf-8"))
    v_proto = vj.get("protocol") if isinstance(vj, dict) else None
    visual = vj.get("visual_geometry") if isinstance(vj, dict) else None
    ctx.blade = visual.get("blade_size_m") if isinstance(visual, dict) else None
    if ("specimen" in ctx.bodies and isinstance(ctx.blade, list)
            and len(ctx.blade) == 3
            and all(ctx._finite_num(x) is not None and x > 0
                    for x in ctx.blade)):
        ctx.bodies["specimen"]["blade_dims_m"] = tuple(ctx.blade)
    if isinstance(v_proto, dict):
        base_proto = dict(ctx.proto) if isinstance(ctx.proto, dict) else {}
        merged_cm = _deep_merge_contact_materials(
            base_proto.get("contact_materials"),
            v_proto.get("contact_materials"))
        ctx.proto = {**base_proto, **v_proto}
        if merged_cm:
            ctx.proto["contact_materials"] = merged_cm


def _apply_protocol_fields(ctx):
    if isinstance(ctx.proto, dict):
        if (ctx._finite_num(ctx.proto.get("source_density_kg_m3")) is not None
                and float(ctx.proto["source_density_kg_m3"]) > 0):
            ctx.source_density_kg_m3 = float(ctx.proto["source_density_kg_m3"])
        if (isinstance(ctx.proto.get("box_size_m"), list)
                and len(ctx.proto["box_size_m"]) == 3):
            ctx.box_dims_m = tuple(map(float, ctx.proto["box_size_m"]))
        if ctx.proto.get("lid_thickness_m"):
            ctx.lid_thickness = float(ctx.proto["lid_thickness_m"])
        _apply_collider_descriptions(ctx)
    ctx.entries = _deep_merge_contact_materials(
        ctx.proto.get("contact_materials") if isinstance(ctx.proto, dict) else None,
        ctx.cfg_doc.get("contact_materials") if isinstance(ctx.cfg_doc, dict) else None,
    )
    ctx.read_contact_materials(ctx.entries)


def _apply_collider_descriptions(ctx):
    fc_desc = str(ctx.proto.get("floor_collider", ""))
    cm_desc = str(ctx.proto.get("contact_meter", ""))
    if "cup" in cm_desc.lower() or "rim" in fc_desc.lower():
        ctx.is_open_vessel = True
        m_col = _MM_COLLIDER_RE.search(fc_desc)
        if m_col:
            ctx.vessel_r_m = float(m_col.group(1)) * 0.001
            ctx.vessel_floor_h_m = float(m_col.group(2)) * 0.001



def _stage_contact_parameters(ctx):
    """Resolve contact parameters and the physical seed."""
    ctx.geometry = {}
    if all(isinstance(ctx.sdoc.get(key), dict) and ctx.sdoc[key].get("role")
           for key in ("specimen", "support")):
        ctx.geometry = rigid_fields(ctx.sdoc, ctx.ev_variant, ctx.proto, ctx.bodies)
        if ctx.geometry["support_boundary_b"] == "rail_supported":
            checkout = ctx.resources.get("asset_root")
            if checkout is None:
                source = ctx.ev_files.get("states_npz", ctx.canonical_root)
                checkout = next((p for p in source.parents if (p / "assets" / "models").is_dir()), None)
            if checkout is None:
                checkout = _default_asset_root(ctx.canonical_root)
            ctx.geometry.update(rail_fixture_fields(ctx.geometry, ctx.bodies, checkout, ctx.ev_files.get("fixture_usd")))
        ctx.mass_kg = ctx.geometry.get("mass_kg", ctx.mass_kg)
        if ctx.geometry["target_mass_kg"] is not None:
            ctx.target_mass_kg = ctx.geometry["target_mass_kg"]
        ctx.is_open_vessel |= ctx.geometry["secondary_shape"] == "open_cyl_vessel"
        ctx.contact_mu = ctx.geometry["contact_mu"]
        if "contact_kd" in ctx.geometry:
            ctx.contact_kd = ctx.geometry["contact_kd"]
    ctx.has_body_geometry = any(ctx.geometry.get(key) for key in
                            ("primary_dims_m", "secondary_dims_m", "primary_shape", "secondary_shape"))
    if not ctx.has_body_geometry:
        physical = contact_parameters(ctx.entries, contact_pair_names(ctx.bodies), ctx.bodies)
        ctx.contact_mu = physical.get("contact_mu", ctx.contact_mu)
        ctx.contact_kd = physical.get("contact_kd", ctx.contact_kd)
        primary, secondary = (ctx.bodies.get(name, {}) for name in contact_pair_names(ctx.bodies))
        ctx.mass_kg = primary.get("mass_kg", ctx.mass_kg)
        ctx.target_mass_kg = secondary.get("mass_kg", ctx.target_mass_kg)
    elif ctx.contact_kd is None and ctx.entries:
        # Preserve authored support contact_kd even when BOTH scene bodies and physical_spec are present.
        physical = contact_parameters(ctx.entries, contact_pair_names(ctx.bodies), ctx.bodies)
        if physical.get("contact_kd") is not None:
            ctx.contact_kd = physical["contact_kd"]
        elif not ctx.bodies:
            for key, ctx.props in sorted(ctx.entries.items()):
                if isinstance(ctx.props, dict) and "support" in key.lower() and "mount" not in key.lower():
                    kd_c = ctx._finite_num(ctx.props.get("kd"))
                    if kd_c is not None:
                        ctx.contact_kd = kd_c
                        break
        if ctx.contact_kd is not None:
            ctx.geometry["contact_kd"] = ctx.contact_kd
    if ctx.contact_kd is None and isinstance(ctx.proto, dict):
        top_kd = ctx._finite_num(ctx.proto.get("contact_kd"))
        if top_kd is not None:
            ctx.contact_kd = top_kd
            if ctx.geometry:
                ctx.geometry.setdefault("contact_kd", ctx.contact_kd)

