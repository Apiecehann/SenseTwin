"""Compatibility facade for the layer3 renderer package."""
from .render.constants import GLOBAL_MIC_GAIN
from .render.renderer import PBRPhysicalRenderer
from .distributed_contact import driven_modes, render_grains

__all__ = [
    "GLOBAL_MIC_GAIN",
    "PBRPhysicalRenderer",
    "driven_modes",
    "render_grains",
]
