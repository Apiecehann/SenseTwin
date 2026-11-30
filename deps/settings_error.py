"""The refusal a settings file gets, and the words it is phrased in.

Every half of :mod:`deps.settings` raises :class:`ConfigFileError` — the file could not be read, a setting is not one
the class declares, a value is the wrong shape — and every message is built from the same two readings of a value:
:func:`_kind` for what the file wrote and :func:`_names` for the fields a block does have. They live here rather than
beside the typing engine so that the loader and the engine can each raise the one error without importing the other.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

_MAX_NAMED = 12
"""How many field names an "unknown setting" error lists before eliding the rest [-]. The root config has 58."""


class ConfigFileError(ValueError):
    """Raised when a settings file cannot be turned into a config.

    Attributes:
        path: The file the setting came from.
        setting: Dotted path of the setting, e.g. ``"cameras.views"``; empty when the file as a whole is at fault.
        problem: What is wrong with it, phrased to follow the setting.
    """

    def __init__(self, path: str | Path, setting: str = "", problem: str = ""):
        self.path = Path(path)
        self.setting = setting
        self.problem = problem
        head = f"{self.path}: " + (f"{setting}: " if setting else "")
        super().__init__(head + problem)


def _is_config(value: Any) -> bool:
    """Returns whether a value is a config *instance* (rather than a class, a dict or a scalar)."""
    return hasattr(value, "__dataclass_fields__") and not isinstance(value, type)


def _is_config_class(value: Any) -> bool:
    """Returns whether a value is a config *class* (a dataclass type rather than an instance of one)."""
    return isinstance(value, type) and hasattr(value, "__dataclass_fields__")


def _name(hint: Any) -> str:
    """Returns an annotation as a short readable name, for an error message."""
    if hint is None:
        return "unresolved"
    return getattr(hint, "__name__", None) or str(hint).replace("typing.", "")


def _kind(value: Any) -> str:
    """Returns a short description of a value for an error message."""
    if _is_config(value):
        return f"a {type(value).__name__} block"
    if isinstance(value, bool):
        return "a flag"
    if isinstance(value, (int, float)):
        return "a number"
    if isinstance(value, str):
        return "a string"
    if isinstance(value, Mapping):
        return "a mapping"
    if isinstance(value, (list, tuple)):
        return "a list"
    if callable(value):
        return "a function"
    return f"a {type(value).__name__}"


def _names(obj: Any) -> str:
    """Returns the field names of a config object or mapping, elided past :data:`_MAX_NAMED`."""
    names = sorted(obj) if isinstance(obj, Mapping) else sorted(
        k for k in getattr(obj, "__dataclass_fields__", {}) if not k.startswith("_")
    )
    if len(names) <= _MAX_NAMED:
        return ", ".join(names)
    return ", ".join(names[:_MAX_NAMED]) + f", and {len(names) - _MAX_NAMED} more"
