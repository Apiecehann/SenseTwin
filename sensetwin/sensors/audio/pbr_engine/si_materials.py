"""Compatibility facade for the SI material package."""
from __future__ import annotations

from .material.si.knobs import (
    _KNOB_LOG_RANGES,
    _KNOB_NAMES,
    _OPTIONAL_POS_FLOOR,
    _MU_MIN,
    _MU_SPAN,
    _MU_STATIC_MAX,
    _DEFAULT_MU_RATIO,
    _HOLLOWNESS_DECADE_SPAN,
    _knob,
    _knob_optional,
    _inv_knob,
    _validate_unit,
    _infer_category,
    _CATEGORY_POISSON,
    _CATEGORY_ETA_EXP,
    _CATEGORY_STRIP,
)
from .material.si.knob_types import PrincipledAcousticKnobs
from .material.si.prior_knobs import SIMaterialKnobsMixin
from .material.si.prior import SIMaterialPrior
from .material.si.catalog import (
    _prior,
    SI_MATERIALS,
    _ALIASES,
    resolve_si_material,
)

__all__ = [
    "PrincipledAcousticKnobs",
    "SIMaterialPrior",
    "SI_MATERIALS",
    "resolve_si_material",
]
