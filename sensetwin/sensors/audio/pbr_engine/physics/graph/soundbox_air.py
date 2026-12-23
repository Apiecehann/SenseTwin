"""Oriented acoustic faces of a perforated, installed thin shell."""

import numpy as np
from scipy.sparse import vstack

from ..shared_air import AirGrid, SharedAir, Wall
from ..string_mesh import require


def _inside(box, xy):
    """Radial edge intersection on the star-shaped polygon."""
    delta = np.asarray(box.outline) - box.center
    angles = np.arctan2(delta[:, 1], delta[:, 0])
    order = np.argsort(angles)
    ray = xy - box.center
    theta = np.arctan2(ray[..., 1], ray[..., 0])
    index = np.searchsorted(angles[order], theta) % len(order)
    a = delta[order[index-1]]
    b = delta[order[index]]
    x, y = np.moveaxis(b-a, -1, 0)
    return x*(ray[..., 1]-a[..., 1]) > y*(ray[..., 0]-a[..., 0])


def _plane(axis, position):
    i = int(np.argmin(abs(axis-position)))
    require(abs(axis[i]-position) < 1e-12, "missing panel plane")
    require(0 < i < len(axis)-1, "exterior layer required")
    return i


def _faces(axis, flag, planes):
    for index in np.argwhere(flag):
        plane = int(planes[index[axis]])
        span = tuple(slice(i, i+1) for i in np.delete(index, axis))
        yield axis, plane, span


def _shell(box, axes, base, rotation):
    x, y, z = axes
    lo = _plane(z, base[2])
    hi = _plane(z, base[2]+box.depth)
    centers = [(a[:-1] + a[1:])/2 for a in (x, y)]
    xy = np.stack(np.meshgrid(*centers, indexing="ij"), axis=-1)
    xy = (xy - base[:2]) * rotation[:2]
    interior = _inside(box, xy)
    hole = np.linalg.norm(xy-box.center, axis=2) < box.radius
    require(hole.any(), "unresolved aperture")
    require((interior & ~hole).any(), "unresolved top")
    require(not np.any(interior[[0, -1]]), "missing lateral exterior")
    require(not np.any(interior[:, [0, -1]]), "missing lateral exterior")
    cap = np.stack([interior, interior & ~hole], axis=2)
    yield from _faces(2, cap, (lo, hi))
    for k in (0, 1):
        side = np.diff(interior, axis=k)
        depth = np.arange(len(z)-1)
        mask = side[..., None] & (depth >= lo) & (depth < hi)
        yield from _faces(k, mask, np.arange(1, len(axes[k])-1))


def _outer(axes):
    for k, a in enumerate(axes):
        yield Wall(k, 0, 1)
        yield Wall(k, len(a)-1, -1)


def _center(axes, axis, plane, span):
    p = []
    tangent = list(axes)
    tangent.pop(axis)
    for a, s in zip(tangent, span):
        p.append((a[s.start]+a[s.stop])/2)
    return np.insert(p, axis, axes[axis][plane])


def _rows(structure, centers, base, rotation):
    """Thin wall trace is constant per physical face."""
    blocks, ids = [], []
    for k in range(3):
        locations = [(i, p) for i, (a, p) in enumerate(centers) if k == a]
        if locations:
            numbers, xyz = zip(*locations)
            local = (np.array(xyz) - base) * rotation
            block = structure.trace(local[:, :2], local[:, 2], k)
            blocks.append(block * rotation[k])
            ids.extend(numbers)
    positive = vstack(blocks, format="csr")[np.argsort(ids)]
    both = vstack((positive, -positive), format="csr")
    return both[np.arange(len(ids)*2).reshape(2, -1).T.ravel()]


def _walls(box, axes, base, rotation):
    walls, centers = [], []
    for k, plane, span in _shell(box, axes, base, rotation):
        centers.append((k, _center(axes, k, plane, span)))
        for side in (1, -1):
            walls.append(Wall(k, plane, side, span, len(walls)))
    return walls, centers


def couple(box, structure, axes, base, rotation, radiating):
    axes = AirGrid(axes).axes
    walls, centers = _walls(box, axes, base, rotation)
    openings = tuple(_outer(axes)) if radiating else ()
    grid = AirGrid(axes, tuple(walls), openings)
    return SharedAir(grid), _rows(structure, centers, base, rotation)
