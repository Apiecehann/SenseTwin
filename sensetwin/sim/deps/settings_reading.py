"""The light half of the settings mechanism: a file becomes a mapping, and no config class is imported.

:func:`read_settings` is what a caller uses to inspect, list or hand on a settings file before the class that gives it
meaning exists — the same reason :func:`tasks.registry.registration` answers "which tasks exist" without the stack.
:class:`_StrictLoader` is the ``SafeLoader`` beneath it, which refuses a key set twice rather than keeping the last one
silently. The half that types the mapping against a class is in :mod:`deps.settings_types`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import yaml

from sensetwin.sim.deps.settings_error import ConfigFileError, _kind


class _DuplicateKey(Exception):
    """Raised by :class:`_StrictLoader` and turned into a :class:`ConfigFileError` by :func:`read_settings`."""

    def __init__(self, key: Any):
        self.key = key
        super().__init__(str(key))


class _StrictLoader(yaml.SafeLoader):
    """A ``SafeLoader`` that refuses a mapping key set twice instead of keeping the last one silently."""


def _construct_mapping(loader: yaml.SafeLoader, node: yaml.MappingNode, deep: bool = False) -> dict:
    """Builds a mapping, refusing duplicates. Registered as the constructor for ``DEFAULT_MAPPING_TAG``."""
    mapping: dict[Any, Any] = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=deep)
        if key in mapping:
            raise _DuplicateKey(key)
        mapping[key] = loader.construct_object(value_node, deep=deep)
    return mapping


_StrictLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _construct_mapping)


def read_settings(path: str | Path) -> tuple[Path, dict[str, Any]]:
    """Reads a file as a mapping of settings. **No config class is imported.**

    The light half, split from :func:`build` so that a file can be inspected, listed or handed on without the class —
    the same reason :func:`tasks.registry.registration` answers "which tasks exist" without the stack.

    Args:
        path: The file to read.

    Returns:
        The path as it was named, and the mapping it holds.

    Raises:
        ConfigFileError: If the file cannot be read or parsed, or does not hold a mapping.
    """
    source = Path(path)
    try:
        text = source.read_text(encoding="utf-8")
    except OSError as exc:
        raise ConfigFileError(source, "", f"cannot be read: {exc}") from None
    try:
        data = yaml.load(text, Loader=_StrictLoader)
    except _DuplicateKey as exc:
        raise ConfigFileError(source, str(exc.key), "is set twice in this file") from None
    except yaml.YAMLError as exc:
        raise ConfigFileError(source, "", f"is not valid YAML: {exc}") from None
    if not isinstance(data, Mapping):
        if data is None:
            raise ConfigFileError(source, "", "is empty, and a settings file holds a mapping of settings")
        raise ConfigFileError(source, "", f"holds {_kind(data)}, and a settings file holds a mapping of settings")
    return source, {key: value for key, value in data.items()}
