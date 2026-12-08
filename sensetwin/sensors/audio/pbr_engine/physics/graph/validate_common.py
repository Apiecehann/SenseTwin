"""Shared numeric predicates for assembly validation."""
from __future__ import annotations

import math


def is_positive(value: float) -> bool:
    """True for a finite number greater than zero."""
    return (
        isinstance(value, (int, float))
        and math.isfinite(value)
        and value > 0.0
    )
