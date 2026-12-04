"""Explicit forwarding helpers for deprecated legacy import paths."""

from __future__ import annotations

import warnings
from collections.abc import Mapping
from importlib import import_module
from types import ModuleType
from typing import Any, MutableMapping


def _mark_deprecated_import(
    scope: MutableMapping[str, Any],
    canonical: str,
) -> None:
    """Marks a legacy forwarding module and warns on import."""
    legacy = str(scope.get("__name__", canonical))
    message = (
        f"{legacy} is a deprecated compatibility import; "
        f"import {canonical} instead."
    )
    scope["__deprecated__"] = message
    scope["__replacement__"] = canonical
    warnings.warn(message, DeprecationWarning, stacklevel=3)


def forward(scope: MutableMapping[str, Any], canonical: str) -> ModuleType:
    """Forwards a deprecated module to one canonical module."""
    return forward_split(scope, canonical, {})


def forward_split(
    scope: MutableMapping[str, Any],
    canonical: str,
    extra: Mapping[str, str],
) -> ModuleType:
    """Forwards a deprecated module to its canonical and split owners."""
    module = import_module(canonical)
    modules: dict[str, ModuleType] = {canonical: module}
    owners = dict(extra)

    def __getattr__(name: str) -> Any:
        owner = owners.get(name, canonical)
        if owner not in modules:
            modules[owner] = import_module(owner)
        return getattr(modules[owner], name)

    def __dir__() -> list[str]:
        names = set(globals()) | set(dir(module)) | set(owners)
        return sorted(names)

    scope["__getattr__"] = __getattr__
    scope["__dir__"] = __dir__
    exported = getattr(module, "__all__", ())
    scope["__all__"] = tuple(dict.fromkeys((*exported, *owners)))
    _mark_deprecated_import(scope, canonical)
    return module
