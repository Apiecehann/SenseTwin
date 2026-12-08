"""Sample rate and extraction-side regular expressions."""
from __future__ import annotations

import re

from ..core.constants import SR

_MM_COLLIDER_RE = re.compile(
    r"r\s*=\s*(\d+(?:\.\d+)?)\s*mm.*?h\s*=\s*(\d+(?:\.\d+)?)\s*mm",
    re.IGNORECASE)

_SLIDE_PROFILE_RE = re.compile(
    r'slide_profile_m\s*=\s*"(\[[^\"]+\])"')
