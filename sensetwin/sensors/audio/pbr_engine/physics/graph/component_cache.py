"""Private, thread-safe reuse of posed element component models."""
from __future__ import annotations

from collections.abc import Mapping
from concurrent.futures import Future
from copy import copy
from dataclasses import fields, is_dataclass
from threading import Lock
from types import MappingProxyType

import numpy as np

from ...core.cache import DEFAULT_CACHE_BYTES, ByteLRU
from .elements import build_component as _registry_build_component
from .model import ComponentModel
from .spec import ElementSpec


def build_component(element: ElementSpec,
                    named: frozenset[str]) -> ComponentModel:
    """Delegate through the registry so instrumentation can wrap builds."""
    return _registry_build_component(element, named)


def _array_copy(value: np.ndarray, writeable: bool) -> np.ndarray:
    array = value.copy()
    array.setflags(write=writeable)
    return array


def _mapping_copy(value: Mapping, writeable: bool) -> dict:
    if not writeable:
        return MappingProxyType({
            key: _snapshot(item, False) for key, item in value.items()
        })
    return {key: _snapshot(item, True) for key, item in value.items()}


def _dataclass_copy(value, writeable: bool):
    clone = copy(value)
    for field in fields(value):
        object.__setattr__(
            clone, field.name, _snapshot(getattr(value, field.name), writeable)
        )
    return clone


def _object_copy(value, writeable: bool):
    clone = copy(value)
    clone.__dict__.update(
        {key: _snapshot(item, writeable)
         for key, item in value.__dict__.items()}
    )
    return clone


def _snapshot(value, writeable: bool):
    if isinstance(value, np.ndarray):
        return _array_copy(value, writeable)
    if isinstance(value, Mapping):
        return _mapping_copy(value, writeable)
    return _structured_snapshot(value, writeable)


def _structured_snapshot(value, writeable: bool):
    if _is_sequence(value):
        return _sequence_snapshot(value, writeable)
    if is_dataclass(value):
        return _dataclass_copy(value, writeable)
    return _object_snapshot(value, writeable)


def _object_snapshot(value, writeable: bool):
    if hasattr(value, "__dict__"):
        return _object_copy(value, writeable)
    return value


def _sequence_snapshot(value, writeable: bool):
    return tuple(_snapshot(item, writeable) for item in value)


def _is_sequence(value) -> bool:
    return isinstance(value, (tuple, list))


class ComponentBuildCache:
    """Reuse one component per actual element spec and named-port set.

    Canonical snapshots own read-only arrays and aperture state. Each caller
    receives a detached snapshot, so mutable consumers cannot affect another
    source. The cache is intentionally private to a preparation/render scope.
    """

    def __init__(self, max_entries: int = 256, *,
                 max_bytes: int = DEFAULT_CACHE_BYTES,
                 cache_assemblies: bool = False) -> None:
        self._lock = Lock()
        self._entries = ByteLRU(max_entries, max_bytes)
        self._assemblies = (ByteLRU(64, DEFAULT_CACHE_BYTES)
                            if cache_assemblies else None)
        self._hits = 0
        self._misses = 0

    @property
    def hits(self) -> int:
        with self._lock:
            return self._hits

    @property
    def misses(self) -> int:
        with self._lock:
            return self._misses

    @property
    def byte_stats(self) -> dict[str, int]:
        with self._lock:
            return self._entries.byte_stats

    @property
    def stats(self) -> dict[str, int]:
        """A consistent counter snapshot for preparation metadata."""
        with self._lock:
            return {
                "hits": self._hits,
                "misses": self._misses,
                "entries": len(self._entries),
            }

    def assembly(self, spec):
        """Return one exact-spec compiled assembly when retention is enabled."""
        with self._lock:
            return None if self._assemblies is None else self._assemblies.get(
                spec)

    def store_assembly(self, spec, compiled) -> None:
        """Retain one immutable exact-spec compile within the byte budget."""
        with self._lock:
            if self._assemblies is not None:
                self._assemblies.put(spec, compiled)

    def clear(self) -> None:
        """Release component and optional compiled-assembly retention."""
        with self._lock:
            self._entries = ByteLRU(
                self._entries.max_entries, self._entries.max_bytes)
            if self._assemblies is not None:
                self._assemblies = ByteLRU(
                    self._assemblies.max_entries,
                    self._assemblies.max_bytes)
            self._hits = self._misses = 0

    def component(self, element: ElementSpec,
                  named: frozenset[str]) -> ComponentModel:
        """Build once, or return an isolated copy of the cached component."""
        key = (element, frozenset(named))
        future, owner = self._claim(key)
        if not owner:
            return _snapshot(future.result(), True)
        try:
            snapshot = _snapshot(build_component(*key), False)
        except BaseException as error:
            with self._lock:
                self._entries.discard(key)
            future.set_exception(error)
            raise
        future.set_result(snapshot)
        with self._lock:
            self._store(key, future)
        return _snapshot(snapshot, True)

    def _store(self, key, future) -> None:
        if key in self._entries:
            self._entries.put(key, future)

    def _claim(self, key) -> tuple[Future, bool]:
        with self._lock:
            future = self._entries.get(key)
            if future is not None:
                self._hits += 1
                return future, False
            future = Future()
            self._entries.put(key, future)
            self._misses += 1
            return future, True


def build_components(elements, named, component_cache=None):
    """Build or reuse components without changing assembly math or order."""
    if component_cache is None:
        return [build_component(element, named.get(element.id, frozenset()))
                for element in elements]
    return [component_cache.component(
        element, named.get(element.id, frozenset())) for element in elements]
