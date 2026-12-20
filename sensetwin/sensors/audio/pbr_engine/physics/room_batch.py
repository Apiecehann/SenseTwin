"""Replaceable room path batch for one emission scene."""
from collections.abc import Iterable, Mapping
from dataclasses import InitVar, dataclass
from itertools import product
from typing import Protocol

import numpy as np

from .exterior import real_array, require
from .room_geometry import Panel, SegmentQuery, cpu_hits, point, validate
from .room_paths import FULL, Arrival, arrivals


def _positions(rows):
    xyz = real_array(rows)
    require(len(xyz.shape) == 2, "expected position matrix")
    require(xyz.shape[1] == 3 and len(xyz), "expected xyz rows")
    xyz.flags.writeable = False
    return xyz


@dataclass(frozen=True)
class RoomBatch:
    """Rows in world metres, frozen for the duration of an emission."""

    sources: np.ndarray
    receivers: np.ndarray
    panels: tuple[Panel, ...] = ()
    pitch_m: float = .06
    order: int = 2
    nearby: InitVar[Iterable[str]] = ()

    def __post_init__(self, nearby):
        scene = tuple(self.panels)
        validate(scene, nearby, self.order)
        require(0 < self.pitch_m <= .08, "unsupported quadrature pitch")
        object.__setattr__(self, "panels", scene)
        object.__setattr__(self, "sources", _positions(self.sources))
        object.__setattr__(self, "receivers", _positions(self.receivers))

    def pairs(self):
        return product(range(len(self.sources)), range(len(self.receivers)))

    def solve(self, solver: "PathSolver"):
        """Consume each checked group once, through its final arrival."""
        groups = solver(self)
        require(isinstance(groups, Mapping), "expected path groups")
        require(groups.keys() == set(self.pairs()), "invalid pair coverage")
        return {key: _checked(self, key, groups[key]) for key in self.pairs()}


class PathSolver(Protocol):
    def __call__(
        self, batch: RoomBatch,
    ) -> Mapping[tuple[int, int], Iterable[Arrival]]:
        """(Source row, receiver row) to paths before flight and air."""
        ...


@dataclass(frozen=True)
class CpuPaths:
    query: SegmentQuery = cpu_hits

    def __call__(self, batch: RoomBatch):
        return {
            (i, j): arrivals(batch.sources[i], batch.receivers[j],
                             batch.panels, batch.pitch_m, batch.order,
                             self.query)
            for i, j in batch.pairs()
        }


def _arrival(path, distance):
    require(isinstance(path, Arrival), "expected arrival")
    length = real_array(path.length)
    require(length.ndim == 0, "expected scalar length")
    require(length >= distance * (1 - 1e-9), "short path")
    direction = point(path.direction)
    require(abs(np.linalg.norm(direction) - 1) <= 1e-9, "unit direction")
    taps = real_array(path.taps)
    require(taps.ndim == 1 and taps.size, "expected pressure kernel")
    return Arrival(direction, float(length), taps)


def _direct(path, delta, distance):
    require(np.isclose(path.length, distance, atol=0), "direct length")
    require(np.allclose(path.direction, delta / distance), "direct bearing")
    require(path.taps.shape == FULL.shape, "direct kernel shape")
    require(np.allclose(path.taps, FULL / distance), "direct pressure")


def _checked(batch, key, paths):
    i, j = key
    delta = batch.sources[i] - batch.receivers[j]
    distance = np.linalg.norm(delta)
    require(distance > 0, "coincident monopole and microphone")
    require(isinstance(paths, Iterable), "expected arrival sequence")
    count = 0
    for count, raw in enumerate(paths, 1):
        path = _arrival(raw, distance)
        if not batch.panels:
            require(count == 1, "duplicate direct arrival")
            _direct(path, delta, distance)
        yield path
    require(count, "missing incident arrival")
