"""Compatibility facade for deforming-stock evidence."""
from __future__ import annotations

from .evidence.deformation import cutting_contact, stock_scene, surface_properties

__all__ = ["cutting_contact", "stock_scene", "surface_properties"]
