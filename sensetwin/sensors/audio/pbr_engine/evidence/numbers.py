"""Numeric coercion helpers for authored evidence documents."""
from __future__ import annotations

import math
import re


def _is_finite_number(val) -> bool:
    return not isinstance(val, bool) and isinstance(val, (int, float)) and math.isfinite(val)

def _number(pattern, text):
    match = re.search(pattern, text, re.I)
    return float(match[1]) if match else None
