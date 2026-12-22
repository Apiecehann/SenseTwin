"""Preserve the renderer import for the shared descriptors binding."""

import sys

from ..core import native_descriptors

sys.modules[__name__] = native_descriptors
