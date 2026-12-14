"""Debug/release validation policy for acoustic engine boundaries."""

from __future__ import annotations

import os

_MODES = frozenset({"debug", "release"})
_VALIDATION = os.environ.get("SENSETWIN_PBR_VALIDATION", "debug") != "release"


def validation_enabled() -> bool:
    """Whether public acoustic boundaries validate their inputs."""
    return _VALIDATION


def set_validation_mode(mode: str) -> None:
    """Select ``debug`` validation or unchecked ``release`` boundaries."""
    if mode not in _MODES:
        raise ValueError("acoustic validation mode must be debug or release")
    global _VALIDATION
    _VALIDATION = mode == "debug"
