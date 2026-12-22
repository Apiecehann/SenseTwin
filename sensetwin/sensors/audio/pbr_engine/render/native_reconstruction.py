"""Preserve the renderer import for the shared reconstruction binding."""

import sys

from ..core import native_reconstruction

sys.modules[__name__] = native_reconstruction
