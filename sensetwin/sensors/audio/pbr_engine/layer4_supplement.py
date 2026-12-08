"""Compatibility facade for the WorldSonus fluid supplement."""
from __future__ import annotations

from .supplement import (
    WorldSonusFluidSupplement,
    _is_fluid_supplement_eligible,
    select_fluid_supplement_prompt,
)

__all__ = [
    "WorldSonusFluidSupplement",
    "_is_fluid_supplement_eligible",
    "select_fluid_supplement_prompt",
]
