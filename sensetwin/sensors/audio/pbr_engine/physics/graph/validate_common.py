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


def is_vector(value) -> bool:
    """True for three finite numeric components."""
    return len(value) == 3 and all(
        math.isfinite(float(component)) for component in value
    )


def is_unit_vector(value) -> bool:
    """True for a finite three-vector with unit length."""
    return is_vector(value) and math.isclose(
        math.hypot(*(float(component) for component in value)),
        1.0, rel_tol=1.0e-12, abs_tol=1.0e-12,
    )
