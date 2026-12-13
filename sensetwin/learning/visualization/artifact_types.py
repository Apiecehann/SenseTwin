"""Restore typed records from replay-audio observation manifests."""
from __future__ import annotations

from dataclasses import is_dataclass
from functools import lru_cache
import types as python_types
from typing import Any, Union, get_args, get_origin, get_type_hints


def restore_value(value, hint, arrays, registry=None):
    """Recursively restore a value according to its dataclass annotation."""
    if isinstance(value, dict) and "__array__" in value:
        return arrays[value["__array__"]]
    if isinstance(value, dict) and "__type__" in value:
        cls = _marked_type(value, registry)
        if cls is not None:
            return restore_object(value, cls, arrays, registry)
    if is_dataclass(hint):
        return restore_object(value, hint, arrays, registry)
    origin = get_origin(hint)
    if origin in (Union, python_types.UnionType):
        return _restore_union(value, hint, arrays, registry)
    return _restore_collection(value, hint, arrays, registry)


def _marked_type(value, registry):
    if registry is None:
        return None
    cls = registry.get(value["__type__"])
    if cls is None:
        raise ValueError(
            f"unsupported audio record {value['__type__']!r}")
    return cls


def _restore_union(value, hint, arrays, registry):
    choices = get_args(hint)
    for choice in choices:
        try:
            return restore_value(value, choice, arrays, registry)
        except (TypeError, ValueError, KeyError):
            continue
    return restore_value(value, choices[0], arrays, registry)


def _restore_collection(value, hint, arrays, registry):
    origin = get_origin(hint)
    if origin not in (tuple, list):
        return value
    return _restore_items(value, origin, get_args(hint), arrays, registry)


def _restore_items(value, origin, arguments, arrays, registry):
    item_hint = arguments[0] if arguments else Any
    items = (restore_value(item, item_hint, arrays, registry) for item in value)
    return tuple(items) if origin is tuple else list(items)


@lru_cache(maxsize=None)
def _hints(cls):
    return get_type_hints(cls)


def restore_object(value, cls, arrays, registry=None):
    """Build a dataclass, restoring every supplied annotated field."""
    if isinstance(value, cls):
        return value
    if not isinstance(value, dict):
        raise ValueError(f"{cls.__name__} record must be an object")
    hints = _hints(cls)
    fields = value.get("fields", value)
    return cls(**{name: restore_value(item, hints.get(name, Any), arrays,
                                      registry)
                  for name, item in fields.items()})
