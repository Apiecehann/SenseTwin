"""Atomic publication of independent CPU sources in receiver pascals."""

from copy import deepcopy
from dataclasses import dataclass

import numpy as np

from ..physics.exterior import real_array, require
from ..physics.room_paths import LATENCY
from .publication_sources import Chain, Particles, Patch, Points, Strings


@dataclass(frozen=True)
class Owner:
    name: str
    supplies: tuple[str, ...]
    radiators: tuple[str, ...]
    route: Chain | Particles | Patch | Points | Strings


@dataclass(frozen=True)
class Publication:
    start_sample: int
    pressure_pa: np.ndarray
    evidence: dict


def _label(value):
    require(type(value) is str and value.strip(), "missing identity")
    require(value == value.strip(), "ambiguous identity")
    return value


def _register(claims, keys, name):
    for key in keys:
        require(claims.setdefault(key, name) == name,
                f"overlapping ownership of {key}")


def _unique(labels):
    names = tuple(map(_label, labels))
    require(names and len(set(names)) == len(names), "expected unique IDs")
    return names


class _Track:
    def __init__(self, owner, receivers):
        self.name = _label(owner.name)
        self.route = owner.route
        require(type(self.route) in (Particles, Strings, Patch, Points, Chain),
                "unknown pressure reference")
        delay = 0 if isinstance(self.route, Particles) else LATENCY
        if isinstance(self.route, Points):
            order = tuple(name for _, name in self.route.receivers)
            require(order == receivers, "point receiver order")
        self.pending = np.zeros((delay, len(receivers)))

    def render(self, start, count, record, claims):
        wave, evidence, keys = self.route.render(start, count, record)
        _register(claims, keys, self.name)
        pressure = real_array(wave)
        require(pressure.shape == (count, self.pending.shape[1]),
                "pressure span or receiver mismatch")
        combined = np.vstack((self.pending, pressure))
        self.pending = combined[count:].copy()
        return combined[:count], evidence


class Session:
    """Fixed receiver order. Supply one complete record per owner."""

    latency_samples = LATENCY

    def __init__(self, owners, receivers, *, opening=0):
        self.receivers = _unique(receivers)
        require(type(opening) is int and opening >= 0, "opening sample")
        self.position = opening
        self._claims = {}
        self._tracks = {}
        handles = {}
        for owner in owners:
            _register(handles, (id(owner.route),), owner.name)
            self._add(owner)
        require(self._tracks, "empty publication")
        self._tracks = deepcopy(self._tracks)

    def _add(self, owner):
        track = _Track(owner, self.receivers)
        require(track.name not in self._tracks, "duplicate owner")
        _register(self._claims, _unique(owner.supplies), track.name)
        _register(self._claims, _unique(owner.radiators), track.name)
        self._tracks[track.name] = track

    def replay(self, start, count, records, gains):
        return deepcopy(self).render(start, count, records, gains)

    def render(self, start, count, records, gains):
        require(type(start) is int and start == self.position, "clock")
        require(type(count) is int and 0 < count <= 4096, "block size")
        require(records.keys() == self._tracks.keys(), "incomplete scene")
        gain = real_array(gains)
        require(gain.shape == (len(self.receivers),), "receiver gains")
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            return self._publish(start, count, records, gain)

    def _publish(self, start, count, records, gain):
        tracks = deepcopy(self._tracks)
        claims = self._claims.copy()
        evidence = {}
        pressure = np.zeros((count, len(gain)))
        for name, track in tracks.items():
            part, proof = track.render(start, count, records[name], claims)
            pressure += part
            evidence[name] = proof
        pressure *= gain
        require(np.isfinite(pressure).all(), "receiver overflow")
        result = Publication(start, pressure, deepcopy(evidence))
        self._tracks = tracks
        self._claims = claims
        self.position += count
        return result
