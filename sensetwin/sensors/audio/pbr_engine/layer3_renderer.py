"""Compatibility facade for the layer3 renderer package."""
from .distributed_contact import driven_modes, render_grains
from .layer3 import GLOBAL_MIC_GAIN, PBRPhysicalRenderer

__all__ = [
    "GLOBAL_MIC_GAIN",
    "PBRPhysicalRenderer",
    "driven_modes",
    "render_grains",
]
