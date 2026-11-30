"""The one place that imports the rerun SDK.

A recording layer whose SDK is imported at module import time makes the whole package unimportable on a machine that
does not have rerun — and this repository's export path is deliberately numpy-only so that a data format is testable
without a GPU, a viewer or a server. So the import happens inside the one call that needs it, and its failure is a
:class:`~recording.schema.RecordingError` naming the package and how to install it rather than an ``AttributeError``
somewhere further in.
"""

from __future__ import annotations

from typing import Any

from sensetwin.learning.recording.schema import RecordingError

__all__ = ["SDK_PACKAGE", "import_rerun"]

SDK_PACKAGE: str = "rerun-sdk"
"""The distribution a recording needs; the importable module is ``rerun``."""


def import_rerun() -> Any:
    """Imports rerun, naming the package when it is not there.

    Returns:
        The ``rerun`` module.

    Raises:
        RecordingError: If it is not importable.
    """
    try:
        import rerun as rr  # noqa: PLC0415 - optional dependency, imported where it is used
    except ImportError as exc:
        raise RecordingError(
            f"recording and reading runs needs the rerun SDK, which is not importable: {exc}. Install it with "
            f"`pip install {SDK_PACKAGE}`, or run without recording."
        ) from exc
    return rr
