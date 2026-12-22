"""Preserve the renderer import for the shared moving_distance binding."""

import sys

from ..core import native_moving_distance

sys.modules[__name__] = native_moving_distance
