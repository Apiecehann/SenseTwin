"""Preserve the renderer import for the shared string_job binding."""

import sys

from ..core import native_string_job

sys.modules[__name__] = native_string_job
