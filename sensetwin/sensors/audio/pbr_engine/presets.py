"""Compatibility facade for the preset package."""
from __future__ import annotations

from .material.preset.catalog import MATERIAL_PRESETS
from .material.preset.library import PBRAcousticLibrary
from .material.preset.material_preset import PBRMaterialPreset

__all__ = ["MATERIAL_PRESETS", "PBRAcousticLibrary",
           "PBRMaterialPreset"]
