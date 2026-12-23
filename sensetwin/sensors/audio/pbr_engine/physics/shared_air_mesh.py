"""Conforming moving Cartesian acoustic cells and oriented traces."""
from dataclasses import dataclass

import numpy as np

from .exterior import real_array, require


FLOW = -1
RIGID = -2
OPEN = -3


@dataclass(frozen=True)
class Wall:
    """Cell-edge index and two cell slices in remaining world-axis order."""

    axis: int
    index: int
    side: int
    span: tuple = (slice(None), slice(None))
    port: int | np.ndarray | None = None


def edges(axes):
    result = tuple(real_array(a) for a in axes)
    require(len(result) == 3, "need three axes")
    for a in result:
        require(a.ndim == 1 and len(a) >= 2, "expected edge vector")
        require(np.all(np.diff(a) > 0), "mesh planes crossed")
        a.setflags(write=False)
    return result


def _tangent(axis):
    return tuple(i for i in range(3) if i != axis)


def _plane(shape, wall):
    require(wall.axis in range(3), "invalid axis")
    require(wall.side in (-1, 1), "invalid normal")
    i = wall.index - int(wall.side < 0)
    require(i in range(shape[wall.axis]), "wall faces outside air")
    require(len(wall.span) == 2, "two cell slices required")
    tangents = _tangent(wall.axis)
    span = tuple(_slice(s, shape[k]) for s, k in zip(wall.span, tangents))
    return (i, *span)


def _slice(s, length):
    require(s.step in (None, 1), "require contiguous patch")
    lo = 0 if s.start is None else s.start
    hi = length if s.stop is None else s.stop
    require(0 <= lo < hi <= length, "patch outside mesh")
    return slice(2 * lo, 2 * hi)


def _ports(wall):
    if wall.port is None:
        return RIGID
    ports = np.asarray(wall.port)
    require(ports.dtype.kind in "iu", "need integer port indices")
    require((ports >= 0).all(), "negative port")
    return ports


def _tag(shape, axis):
    a, b = _tangent(axis)
    ids = np.full((shape[axis], 2 * shape[a], 2 * shape[b]), FLOW)
    return ids


def _mirror(positive, negative):
    other = negative[:-1]
    here = positive[1:]
    other[(here != FLOW) & (other == FLOW)] = RIGID
    here[(other != FLOW) & (here == FLOW)] = RIGID
    positive[0][positive[0] == FLOW] = RIGID
    negative[-1][negative[-1] == FLOW] = RIGID


def _boundaries(grid, shape, ids):
    for wall in grid.walls:
        _assign(ids, shape, wall, _ports(wall))
    for wall in grid.openings:
        require(wall.port is None, "radiation cannot be driven")
        require(wall.axis in range(3), "invalid radiation axis")
        require(wall.index in (0, shape[wall.axis]), "internal radiation")
        _assign(ids, shape, wall, OPEN)


def _tags(grid):
    shape = tuple(len(a) - 1 for a in grid.axes)
    ids = {(k, n): _tag(shape, k) for k in range(3) for n in (1, -1)}
    _boundaries(grid, shape, ids)
    for axis in range(3):
        _mirror(ids[axis, 1], ids[axis, -1])
    return ids


def _assign(ids, shape, wall, code):
    at = _plane(shape, wall)
    trace = ids[wall.axis, wall.side]
    require(np.all(trace[at] == FLOW), "duplicate surface")
    trace[at] = code


@dataclass(frozen=True)
class AirGrid:
    """Outer boundaries reflect except for explicit radiation patches."""

    axes: tuple
    walls: tuple = ()
    openings: tuple = ()

    def __post_init__(self):
        object.__setattr__(self, "axes", edges(self.axes))
        object.__setattr__(self, "walls", tuple(self.walls))
        object.__setattr__(self, "openings", tuple(self.openings))

    def traces(self):
        tags = _tags(self)
        ports = np.unique(np.concatenate([
            t[t >= 0] for t in tags.values()
        ]))
        require(np.array_equal(ports, np.arange(len(ports))),
                "ports must be consecutive starting at zero")
        return len(ports), tuple(
            Trace(axis, side, t) for (axis, side), t in tags.items()
        )


class Trace:
    """One incoming family at all left or all right cell endpoints."""

    def __init__(self, axis, side, tag):
        self.axis = axis
        self.side = side
        self.tag = tag
        self.drive = np.nonzero(tag >= 0)
        self.port = tag[self.drive]
        self.air = tag == FLOW
        self.radiate = tag == OPEN
        self.face = slice(int(side < 0), None, 2)
        self.reverse = slice(int(side > 0), None, 2)
        self.tangent = _tangent(axis)

    def area(self, axes):
        x, y = (np.repeat(np.diff(axes[k]), 2) for k in self.tangent)
        return np.outer(x, y)[None] / 4

    def coordinates(self, axes):
        points = tuple(a.repeat(2)[1:-1] for a in axes)
        normal = points[self.axis][self.face]
        ijk = self.drive
        xyz = np.empty((len(self.port), 3))
        xyz[:, self.axis] = normal[ijk[0]]
        for j, k in enumerate(self.tangent):
            xyz[:, k] = points[k][ijk[j + 1]]
        weights = self.area(axes)[0][ijk[1:]]
        return xyz, weights
