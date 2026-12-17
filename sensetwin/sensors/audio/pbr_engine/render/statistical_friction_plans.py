"""Bounded geometry and stationary-facet caches for statistical sliding."""
from __future__ import annotations

from collections import OrderedDict
import math
import numpy as np

from ..physics.slide.plan import compile_two_body_slide_plan

_MAX_PAIRS = 16
_DEFAULT_BYTES = 64 * 1024 * 1024


def deep_size(value):
    """Conservative recursive size including NumPy buffers and plan graphs."""
    buffer = getattr(value, "nbytes", None)
    if buffer is not None:
        return int(buffer)
    return _container_size(value)


def _container_size(value):
    if isinstance(value, dict):
        return _mapping_size(value)
    return _sequence_size(value)


def _sequence_size(value):
    if isinstance(value, (tuple, list, set)):
        return sum(deep_size(item) for item in value)
    return _object_size(value)


def _object_size(value):
    fields = getattr(value, "__dict__", None)
    return deep_size(fields) if fields is not None else 64


def _mapping_size(value):
    return sum(deep_size(key) + deep_size(item)
               for key, item in value.items())


class PairPlanCache:
    """Retain only amplitude-independent geometry and stationary facets."""
    def __init__(self, max_pairs=_MAX_PAIRS, max_bytes=_DEFAULT_BYTES,
                 max_facets=64):
        self.max_pairs = max_pairs
        self.max_bytes = max_bytes
        self.max_facets = max_facets
        self.pairs = OrderedDict()
        self.facets = OrderedDict()
        self.bytes_used = 0
        self.compiles = 0
        self.evictions = 0

    def get_or_compile(self, key, geom_a, geom_b, preload_n,
                       contact_mu=None):
        """Compile current N/mu afresh; cache geometry, never contact plans."""
        geometry = (geom_a, geom_b)
        self._retain_geometry(key, geometry)
        self.compiles += 1
        return compile_two_body_slide_plan(
            geom_a.material_prior, geom_b.material_prior, geom_a, geom_b,
            _measured_mu(contact_mu, key, geom_a, geom_b),
            preload_n=_measured_preload(preload_n, key),
            guided=False,
            rolling=False)

    def _retain_geometry(self, key, geometry):
        size = deep_size(geometry)
        if size > self.max_bytes:
            raise ValueError("Pair geometry exceeds statistical cache limit")
        if key in self.pairs:
            self.bytes_used -= deep_size(self.pairs.pop(key))
        self._make_room(size)
        self.pairs[key] = geometry
        self.bytes_used += size

    def facet(self, key, factory):
        if key in self.facets:
            self.facets.move_to_end(key)
            return self.facets[key]
        value = factory()
        size = deep_size(value)
        if size > self.max_bytes:
            raise ValueError("Texture facet exceeds statistical cache limit")
        self._make_facet_room(size)
        self.facets[key] = value
        self.bytes_used += size
        return value

    def _make_facet_room(self, size):
        while self.facets and (len(self.facets) >= self.max_facets
                               or self.bytes_used + size > self.max_bytes):
            _, old = self.facets.popitem(last=False)
            self.bytes_used -= deep_size(old)
            self.evictions += 1

    def _make_room(self, size):
        while self.pairs and (len(self.pairs) >= self.max_pairs
                              or self.bytes_used + size > self.max_bytes):
            _, old = self.pairs.popitem(last=False)
            self.bytes_used -= deep_size(old)
            self.evictions += 1

    def clear(self):
        self.pairs.clear()
        self.facets.clear()
        self.bytes_used = 0

    def stats(self):
        return {"pair_plans": len(self.pairs), "facet_plans": len(self.facets),
                "pair_limit": self.max_pairs, "facet_limit": self.max_facets,
                "bytes_used": self.bytes_used,
                "byte_limit": self.max_bytes, "compiles": self.compiles,
                "evictions": self.evictions,
                "cached_content": "amplitude_independent_geometry"}


def measured_contact_mu(tracks, mask):
    """Measured tangential-to-normal force ratio over one constant run."""
    load = float(np.sum(tracks["N"][mask]))
    if load <= 0.0:
        return None
    force = float(np.sum(np.linalg.norm(tracks["F"][mask], axis=1)))
    value = force / load
    return value if math.isfinite(value) else None


def _measured_preload(value, key):
    if isinstance(value, bool):
        raise ValueError(
            f"Invalid measured preload for contact {key!r}: {value!r}"
        )
    try:
        preload = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(
            f"Invalid measured preload for contact {key!r}: {value!r}"
        ) from error
    if not math.isfinite(preload) or preload <= 0.0:
        raise ValueError(
            f"Measured preload must be finite and positive for contact "
            f"{key!r}; got {value!r}"
        )
    return preload


def _measured_mu(value, key, geom_a, geom_b):
    if isinstance(value, bool):
        raise ValueError(
            f"Invalid contact_mu for statistical friction; contact {key!r}, "
            f"materials {geom_a.material!r}/{geom_b.material!r}"
        )
    try:
        mu = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(
            f"contact_mu is required for statistical friction; contact "
            f"{key!r}, materials {geom_a.material!r}/{geom_b.material!r}"
        ) from error
    if not math.isfinite(mu) or mu <= 0.0:
        raise ValueError(
            f"contact_mu must be finite and positive for statistical friction; "
            f"contact {key!r}, materials "
            f"{geom_a.material!r}/{geom_b.material!r}; got {value!r}"
        )
    return mu
