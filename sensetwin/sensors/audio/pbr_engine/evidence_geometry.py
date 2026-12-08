"""Compatibility facade for the evidence package."""
from __future__ import annotations

from .evidence.numbers import _is_finite_number, _number
from .evidence.joints import runtime_joint_drives
from .evidence.vessels import (
    receiver_floor_dims,
    tread_at_point,
    seam_panels,
    seam_fraction,
    _seam_panel_interfaces,
    funnel_head,
    bearing_radius,
)
from .evidence.bodies import (
    body_geometry,
    rigid_fields,
    rail_fixture_fields,
)
from .evidence.materials import (
    _json_document_bytes,
    config_document,
    _DESCRIPTIVE_ALIASES,
    material_name,
    tabletop_material_name,
)
from .evidence.assets import (
    _local_asset,
    _asset_key,
    _asset_inventory,
    archived_assets,
    _modal_dims_for_shape,
    scene_bodies,
    _infer_solid_mass_kg,
)
from .evidence.selectors import (
    _PRIMARY,
    _SECONDARY,
    contact_pair_names,
    _prefix_compatible,
    _classify_body_selectors,
    contact_parameters,
)
from .evidence.apply import apply_scene_geometry

__all__ = [
    "_is_finite_number",
    "_number",
    "runtime_joint_drives",
    "receiver_floor_dims",
    "tread_at_point",
    "seam_panels",
    "seam_fraction",
    "_seam_panel_interfaces",
    "funnel_head",
    "bearing_radius",
    "body_geometry",
    "rigid_fields",
    "rail_fixture_fields",
    "_json_document_bytes",
    "config_document",
    "_DESCRIPTIVE_ALIASES",
    "material_name",
    "tabletop_material_name",
    "_local_asset",
    "_asset_key",
    "_asset_inventory",
    "archived_assets",
    "_modal_dims_for_shape",
    "scene_bodies",
    "_infer_solid_mass_kg",
    "_PRIMARY",
    "_SECONDARY",
    "contact_pair_names",
    "_prefix_compatible",
    "_classify_body_selectors",
    "contact_parameters",
    "apply_scene_geometry",
]
