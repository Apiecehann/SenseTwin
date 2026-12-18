"""Validate a task's launch requirements without starting a runtime."""

from __future__ import annotations

import copy
import importlib.metadata
import importlib.util
import sys
from dataclasses import dataclass
from typing import Any

__all__ = [
    "FORBIDDEN_MODULES",
    "LaunchPreflight",
    "forbidden_modules",
    "preflight_launch",
]

FORBIDDEN_MODULES = ("omni", "carb", "isaacsim")


@dataclass(frozen=True, slots=True)
class LaunchPreflight:
    """A launch validation result with runtime facts useful to diagnostics."""

    kit_sources: tuple[str, ...]
    has_ovrtx: bool
    ppisp_version: str | None


def forbidden_modules() -> tuple[str, ...]:
    """Return forbidden Kit modules already present in this process."""
    return tuple(
        prefix
        for prefix in FORBIDDEN_MODULES
        if any(
            name == prefix or name.startswith(f"{prefix}.")
            for name in sys.modules
        )
    )


def _ppisp_version(required: bool) -> str | None:
    """Return the installed PPISP version and enforce an explicit request."""
    found = importlib.util.find_spec("isaaclab_ppisp")
    if found is None:
        return _missing_ppisp(required)
    return _installed_version()


def _missing_ppisp(required: bool) -> None:
    """Raise for a required package, or return no version when optional."""
    if required:
        raise ImportError(
            "the camera asks for PPISP, but isaaclab_ppisp is not installed; "
            "run the dependency installer to add the vendored "
            "isaaclab_ppisp==0.3.1 source"
        )
    return None


def _installed_version() -> str:
    """Return PPISP metadata, including an editable source with no version."""
    try:
        return importlib.metadata.version("isaaclab_ppisp")
    except importlib.metadata.PackageNotFoundError:
        return "0.0.0"


def preflight_launch(
    cfg: Any,
    *,
    requires_ppisp: bool = False,
    launcher_args: Any = None,
) -> LaunchPreflight:
    """Validate a config copy through IsaacLab's launch scan."""
    before = forbidden_modules()
    try:
        from isaaclab.app.sim_launcher import validate_launch
    except ModuleNotFoundError:
        if before:
            raise RuntimeError(
                "a kitless launch already imported forbidden Kit module(s) "
                f"{list(before)} before preflight"
            ) from None
        raise

    scan, kit_sources = validate_launch(
        copy.deepcopy(cfg),
        launcher_args,
    )
    # Isaac Lab falls back to Kit when a config has no physics declaration.
    # That fallback alone cannot authorize an already-loaded Kit runtime.
    if not kit_sources or kit_sources == ("the default Isaac Sim / Kit runtime",):
        if before:
            raise RuntimeError(
                "a kitless launch already imported forbidden Kit module(s) "
                f"{list(before)} before preflight"
            )
        after = forbidden_modules()
        if after:
            raise RuntimeError(
                "launch preflight imported forbidden Kit module(s) "
                f"{list(after)}; this process is not kitless"
            )
    return LaunchPreflight(
        kit_sources=tuple(kit_sources),
        has_ovrtx=bool(getattr(scan, "has_ovrtx", False)),
        ppisp_version=_ppisp_version(requires_ppisp),
    )
