"""Finite rectangular boundaries and batched open-segment queries."""
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from .exterior import real_array, require


def point(values):
    xyz = real_array(values)
    require(xyz.shape == (3,), "expected xyz")
    return xyz


@dataclass(frozen=True)
class Panel:
    """Two opposite corners in metres, pressure reflection at each hit."""

    name: str
    lower: tuple
    upper: tuple
    reflection: float

    def __post_init__(self):
        extent = point(self.upper) - point(self.lower)
        require((extent > 0).sum() == 2, "two positive extents required")
        require((extent == 0).sum() == 1, "expected flat panel")
        require(bool(self.name), "missing surface identity")
        require(abs(self.reflection) <= 1, "active boundary")

    @property
    def axis(self):
        return np.argmin(np.subtract(self.upper, self.lower))

    def offset(self, xyz):
        return xyz[..., self.axis] - self.lower[self.axis]

    def mirror(self, xyz):
        image = xyz.copy()
        image[self.axis] -= 2 * self.offset(xyz)
        return image

    def intersection(self, start, end):
        a = self.offset(start)
        d = a - self.offset(end)
        t = a / np.where(d == 0, 1., d)
        xyz = start + t[..., None] * (end - start)
        inside = (xyz >= np.subtract(self.lower, 1e-10))
        inside &= (xyz <= np.add(self.upper, 1e-10))
        valid = (d != 0) & (t > 1e-10) & (t < 1 - 1e-10)
        return np.where(valid & inside.all(axis=-1), t, np.inf), xyz

    def cells(self, pitch):
        extent = np.subtract(self.upper, self.lower)
        count = np.maximum(1, np.ceil(extent / pitch))
        require(count.prod() <= 4096, "panel quadrature limit")
        step = extent / count
        indices = np.indices(count.astype(int)).reshape(3, -1).T
        return self.lower + step * (indices + .5), step[step > 0].prod()


class SegmentQuery(Protocol):
    def __call__(self, panels, starts, ends) -> np.ndarray:
        """N pairs of xyz rows to N nearest indices, -1 on miss."""
        ...


def cpu_hits(panels, starts, ends):
    a, b = real_array(starts), real_array(ends)
    require(a.shape == b.shape, "misaligned segment endpoints")
    require(a.ndim == 2 and a.shape[1] == 3, "expected xyz rows")
    distance = np.full(len(a), np.inf)
    hit = np.full(len(a), -1)
    for i, panel in enumerate(panels):
        fraction, _ = panel.intersection(a, b)
        closer = fraction < distance
        hit[closer] = i
        distance[closer] = fraction[closer]
    return hit


def _overlap(a, b):
    span = np.minimum(a.upper, b.upper) - np.maximum(a.lower, b.lower)
    return (span >= 0).all() and (span > 0).sum() == 2


def validate(panels, nearby, order):
    names = {p.name for p in panels}
    require(len(names) == len(panels), "duplicate surface")
    require(names.isdisjoint(nearby), "exterior already owns surface")
    require(type(order) is int and 1 <= order <= 64, "reflection order")
    n = len(panels)
    branches = max(1, n - 1)
    total = sum(n * branches**i for i in range(order))
    require(total <= 8192, "reflection tree limit")
    for i, panel in enumerate(panels):
        for other in panels[:i]:
            require(not _overlap(panel, other), "overlapping surfaces")
