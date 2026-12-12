"""Restore typed records from replay-audio observation manifests."""
from __future__ import annotations

from dataclasses import is_dataclass
import types
from typing import Any, Union, get_args, get_origin, get_type_hints


def restore_value(value, hint, arrays):
    """Recursively restore a value according to its dataclass annotation."""
    if is_dataclass(hint):
        return restore_object(value, hint, arrays)
    origin = get_origin(hint)
    if origin in (Union, types.UnionType):
        return _restore_union(value, hint, arrays)
    return _restore_collection(value, hint, arrays)


def _restore_union(value, hint, arrays):
    choices = get_args(hint)
    for choice in choices:
        try:
            return restore_value(value, choice, arrays)
        except (TypeError, ValueError, KeyError):
            continue
    return restore_value(value, choices[0], arrays)


def _restore_collection(value, hint, arrays):
    origin = get_origin(hint)
    if origin not in (tuple, list):
        return value
    return _restore_items(value, origin, get_args(hint), arrays)


def _restore_items(value, origin, arguments, arrays):
    item_hint = arguments[0] if arguments else Any
    items = (restore_value(item, item_hint, arrays) for item in value)
    return tuple(items) if origin is tuple else list(items)


def restore_object(value, cls, arrays):
    """Build a dataclass, restoring every supplied annotated field."""
    if isinstance(value, cls):
        return value
    if not isinstance(value, dict):
        raise ValueError(f"{cls.__name__} record must be an object")
    hints = get_type_hints(cls)
    return cls(**{name: restore_value(item, hints.get(name, Any), arrays)
                  for name, item in value.items()})
