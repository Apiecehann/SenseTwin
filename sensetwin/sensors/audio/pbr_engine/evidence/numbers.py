"""Numeric coercion helpers for authored evidence documents."""
from __future__ import annotations

import math
import re

from ..core.numeric import numeric


def _is_finite_number(val) -> bool:
    return not isinstance(val, bool) and isinstance(val, (int, float)) and math.isfinite(val)

def _number(pattern, text):
    match = re.search(pattern, text, re.I)
    return float(match[1]) if match else None

def converted(values, factor, unit=1., power=0):
    params = [factor, unit, power]
    return tuple(map(float, numeric(633, params, values, len(values))))


def scaled(value, factor):
    return converted([value], factor)[0]


def radius_from_dims(dims):
    return float(numeric(636, [0], dims, 1)[0])
