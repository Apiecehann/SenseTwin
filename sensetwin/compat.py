"""Explicit forwarding helpers for legacy import paths."""

from __future__ import annotations

from importlib import import_module
from types import ModuleType
from typing import Any, MutableMapping


def forward(scope: MutableMapping[str, Any], canonical: str) -> ModuleType:
    """Forwards a legacy module's attributes to one canonical module."""
    module = import_module(canonical)

    def __getattr__(name: str) -> Any:
        return getattr(module, name)

    def __dir__() -> list[str]:
        return sorted(set(globals()) | set(dir(module)))

    scope["__getattr__"] = __getattr__
    scope["__dir__"] = __dir__
    scope["__all__"] = tuple(getattr(module, "__all__", ()))
    return module
