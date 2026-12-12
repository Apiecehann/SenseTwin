"""Render-lifetime cache for fixed component radiation projections."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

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
    """

    def __init__(self):
        self._entries = {}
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
        self._entries[key] = _Entry(aperture, projection)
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
