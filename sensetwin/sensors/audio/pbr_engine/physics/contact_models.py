"""Neutral contact vocabulary shared by authored elements and legacy bodies."""
from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .graph.spec import ElementSpec

SHAPE_CONTACT_MODELS = {
    "solid_block": "block",
    "solid_sphere": "sphere",
    "solid_cylinder": "cylinder",
    "wire_rack": "rack",
    "closed_hollow_box": "box",
    "thin_bowl_shell": "bowl",
    "open_cyl_vessel": "vessel",
    "flat_table": "plate",
    "flat_plate": "plate",
    "isotropic_plate": "plate",
    "orthotropic_plate": "plate",
    "porous_mat": "porous_layer",
    "fixed_wall": "generic",
    "stair_tread": "generic",
}

ELEMENT_CONTACT_MODELS = {
    "plate": "plate",
    "thick_plate": "plate",
    "shell": "vessel",
    "cap": "bowl",
    "porous": "porous_layer",
}

SHELL_CONTACT_MODELS = frozenset({"vessel", "bowl"})


def contact_model_for_element(element: ElementSpec) -> str:
    """Map an authored element to the neutral contact vocabulary."""
    if element.kind == "solid":
        basis = {"sphere": "sphere"}.get(element.solid_basis, "block")
        return basis
    return ELEMENT_CONTACT_MODELS.get(element.kind, "generic")


def contact_model_for_shape(shape: str) -> str:
    """Map one legacy body shape without guessing an unknown shape."""
    try:
        return SHAPE_CONTACT_MODELS[shape]
    except KeyError:
        raise ValueError(f"Unsupported contact shape {shape!r}") from None
