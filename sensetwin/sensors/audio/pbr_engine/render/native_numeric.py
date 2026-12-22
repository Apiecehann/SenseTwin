"""Preserve the renderer import for the shared numeric binding."""

import sys

from ..core import native_numeric

sys.modules[__name__] = native_numeric
