"""Preserve the renderer import for the shared batch binding."""

import sys

from ..core import native_batch

sys.modules[__name__] = native_batch
