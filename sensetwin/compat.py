"""Explicit forwarding helpers for legacy import paths."""

from __future__ import annotations

from collections.abc import Mapping
from importlib import import_module
from types import ModuleType
from typing import Any, MutableMapping


def forward(scope: MutableMapping[str, Any], canonical: str) -> ModuleType:
    """Forwards a legacy module's attributes to one canonical module."""
    return forward_split(scope, canonical, {})


def forward_split(
    scope: MutableMapping[str, Any],
    canonical: str,
    extra: Mapping[str, str],
) -> ModuleType:
    """Forwards names from one canonical module and named split owners."""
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
    return module
