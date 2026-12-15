"""Render-lifetime cache for fixed component radiation projections."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..core.cache import DEFAULT_CACHE_BYTES, ByteLRU
from .radiation_track import project_aperture


@dataclass(frozen=True)
class _Entry:
    aperture: object
    projection: np.ndarray


def _array_key(values, width: int) -> tuple:
    array = np.ascontiguousarray(values, dtype=np.float64)
    if array.ndim != 1 or len(array) != width:
        raise ValueError("radiation cache arrays have invalid shapes")
    return array.shape, array.tobytes()


class ComponentRadiationCache:
    """Reuse full coordinate projections for one prepared observation.

    Component specs are immutable physical identities. Manual sources without
    one retain aperture identity as the conservative fallback. Entries strongly
    retain their aperture so object-id reuse cannot alias a cached projection.
    At most ``max_entries`` least-recently-used projections are retained, so a
    fixed microphone observing moving components cannot grow the cache without
    bound. Eviction changes reuse only; every key still denotes an exact field.
    """

    def __init__(self, max_entries: int = 256, *,
                 max_bytes: int = DEFAULT_CACHE_BYTES):
        if not isinstance(max_entries, int) or max_entries <= 0:
            raise ValueError("max_entries must be a positive integer")
        self.max_entries = max_entries
        self._entries = ByteLRU(max_entries, max_bytes)
        self._hits = 0
        self._misses = 0

    def project(self, aperture, frequencies, receiver, *, component=None):
        """Return a read-only ``(frequency, coordinate)`` Rayleigh field."""
        values = np.asarray(frequencies, dtype=np.float64)
        position = np.asarray(receiver, dtype=np.float64)
        key = self._key(aperture, values, position, component)
        entry = self._entries.get(key)
        if entry is not None:
            self._hits += 1
            return entry.projection
        self._misses += 1
        projection = np.asarray(project_aperture(
            aperture, values, position), dtype=complex)
        projection.setflags(write=False)
        self._entries.put(key, _Entry(aperture, projection))
        return projection

    def _key(self, aperture, frequencies, receiver, component):
        identity = ("component", component) if component is not None else (
            "aperture", id(aperture))
        return (identity, _array_key(frequencies, len(frequencies)),
                _array_key(receiver, 3))

    @property
    def stats(self) -> dict:
        """Hit, miss and retained-entry counts for render diagnostics."""
        return {"hits": self._hits, "misses": self._misses,
                "entries": len(self._entries)}

    @property
    def byte_stats(self) -> dict:
        return self._entries.byte_stats
