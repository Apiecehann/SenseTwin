"""Bounded reuse of deterministic per-capture derivation results."""
from __future__ import annotations

from collections import OrderedDict


class DerivationCache:
    """Retain a small absolute-capture-keyed working set without history."""

    def __init__(self, max_entries: int = 512) -> None:
        if max_entries <= 0:
            raise ValueError("derivation cache capacity must be positive")
        self.max_entries = int(max_entries)
        self._entries = OrderedDict()

    def get(self, key):
        value = self._entries.get(key)
        if value is not None:
            self._entries.move_to_end(key)
        return value

    def put(self, key, value) -> None:
        self._entries[key] = value
        self._entries.move_to_end(key)
        while len(self._entries) > self.max_entries:
            self._entries.popitem(last=False)

    def __len__(self):
        return len(self._entries)
