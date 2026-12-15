"""Shared retained-byte accounting and entry/byte-bounded LRU storage."""
from __future__ import annotations

from collections import OrderedDict
from collections.abc import Mapping
from concurrent.futures import Future
import sys

import numpy as np

DEFAULT_CACHE_BYTES = 64 * 1024 * 1024


def retained_nbytes(value, seen=None):
    """Count unique arrays and containers reachable from value."""
    seen = set() if seen is None else seen
    identity = id(value)
    if identity in seen:
        return 0
    seen.add(identity)
    return _handler(value)(value, seen)


def _handler(value):
    if isinstance(value, np.ndarray):
        return _array_nbytes
    if isinstance(value, Future):
        return _future_nbytes
    return _container_handler(value)


def _container_handler(value):
    if isinstance(value, Mapping):
        return _mapping_nbytes
    if isinstance(value, (tuple, list, set, frozenset)):
        return _sequence_nbytes
    return _object_nbytes


def _array_nbytes(value, _seen):
    return int(value.nbytes)


def _future_nbytes(value, seen):
    if not value.done() or value.exception() is not None:
        return 0
    return retained_nbytes(value.result(), seen)


def _mapping_nbytes(value, seen):
    own = sys.getsizeof(value)
    return own + sum(retained_nbytes(item, seen)
                     for row in value.items() for item in row)


def _sequence_nbytes(value, seen):
    return sys.getsizeof(value) + sum(
        retained_nbytes(item, seen) for item in value)


def _object_nbytes(value, seen):
    attributes = getattr(value, "__dict__", None)
    if attributes is None:
        return sys.getsizeof(value)
    return sys.getsizeof(value) + retained_nbytes(attributes, seen)


class ByteLRU:
    """Least-recently-used cache with independent entry and byte ceilings."""

    def __init__(self, max_entries=256, max_bytes=DEFAULT_CACHE_BYTES):
        if max_entries <= 0 or max_bytes <= 0:
            raise ValueError("cache limits must be positive")
        self.max_entries = int(max_entries)
        self.max_bytes = int(max_bytes)
        self._entries = OrderedDict()
        self._sizes = {}
        self._bytes = 0

    def get(self, key, default=None):
        if key not in self._entries:
            return default
        self._entries.move_to_end(key)
        return self._entries[key]

    def discard(self, key):
        self._remove(key)

    def put(self, key, value):
        """Retain value if it fits; oversize values remain caller-owned."""
        size = retained_nbytes(value)
        if size > self.max_bytes:
            self._remove(key)
            return False
        self._remove(key)
        self._entries[key] = value
        self._sizes[key] = size
        self._bytes += size
        self._evict()
        return key in self._entries

    def _remove(self, key):
        if key in self._entries:
            self._bytes -= self._sizes.pop(key)
            self._entries.pop(key)

    def _evict(self):
        while len(self._entries) > self.max_entries or (
                self._bytes > self.max_bytes):
            self._remove(next(iter(self._entries)))

    def __len__(self):
        return len(self._entries)

    def __contains__(self, key):
        return key in self._entries

    @property
    def bytes_used(self):
        return self._bytes

    @property
    def byte_stats(self):
        return {"entries": len(self), "bytes": self._bytes,
                "byte_limit": self.max_bytes, "entry_limit": self.max_entries}
