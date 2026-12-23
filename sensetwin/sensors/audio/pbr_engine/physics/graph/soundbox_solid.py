"""Conforming trilinear bridge and inset saddle with bonded base."""

import numpy as np
from scipy.sparse import coo_matrix, eye, block_diag, vstack

from ..string_mesh import require
from .soundbox_grid import gauss

_BITS = np.array(list(np.ndindex(2, 2, 2)))


def _bounds(item):
    width = np.asarray(item.size)
    require(np.min(width) > 0 and item.density > 0, "bad solid")
    return item.center + np.outer([-0.5, 0.5], width)


def _axis(knots, h):
    knots = np.unique(knots)
    spans = np.diff(knots)
    counts = np.ceil(spans / h).astype(int)
    return np.r_[knots[0], knots[0] + np.cumsum(
        np.repeat(spans / counts, counts))]


def _nodes(box, h):
    foot, cap = map(_bounds, box.masses)
    lower, upper = foot
    lo, hi = cap
    require(np.all(lo > lower), "saddle outside bridge")
    require(np.all(hi[:2] < upper[:2]), "saddle overhang")
    require(lo[2] <= upper[2] < hi[2], "unbonded saddle")
    knots = np.sort(np.vstack([foot, cap]), axis=0)
    axes = [_axis(k, h) for k in knots.T]
    return np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1)


def _elements(box, h):
    nodes = _nodes(box, h)
    index = np.array(list(np.ndindex(*(np.array(nodes.shape[:3])-1))))
    corners = index[:, None] + _BITS
    ids = np.ravel_multi_index(tuple(corners.T), nodes.shape[:3]).T
    xyz = nodes.reshape(-1, 3)
    midpoint = xyz[ids].mean(axis=1)
    base, inset = box.masses
    lo, hi = _bounds(inset)
    saddle = np.all((midpoint > lo) & (midpoint < hi), axis=1)
    active = saddle | (midpoint[:, 2] < _bounds(base)[1, 2])
    density = np.where(saddle, inset.density, base.density)
    used, inverse = np.unique(ids[active], return_inverse=True)
    return xyz[used], inverse.reshape(-1, 8), density[active]


def _basis(delta, point):
    f = np.where(_BITS, point, 1 - point)
    shape = np.prod(f, axis=1)
    grad = (2*_BITS - 1) * shape[:, None] / f
    return shape, grad / delta[:, None, :]


def _elastic(wood, grad):
    mu = wood.modulus / (2 * (1 + wood.poisson))
    lam = 2 * mu * wood.poisson / (1 - 2 * wood.poisson)
    normal = np.einsum("nai,nbj->naibj", grad, grad)
    shear = np.einsum("naj,nbi->naibj", grad, grad)
    gram = grad @ grad.transpose(0, 2, 1)
    shear += np.einsum("nab,ij->naibj", gram, np.eye(3))
    return (lam * normal + mu * shear).reshape(-1, 24, 24)


def _assemble(values, cells, size):
    ids = (3*cells[:, :, None] + np.arange(3)).reshape(-1, 24)
    rows = np.repeat(ids, 24, axis=1).ravel()
    cols = np.tile(ids, (1, 24)).ravel()
    return coo_matrix((values.ravel(), (rows, cols)),
                      shape=(size, size)).tocsr()


def _matrices(box, nodes, cells, density):
    delta = nodes[cells[:, -1]] - nodes[cells[:, 0]]
    volume = delta.prod(axis=1)[:, None, None]
    mass = np.zeros((24, 24))
    stiff = np.zeros((len(cells), 24, 24))
    u, _ = gauss(2)
    for point in u[_BITS]:
        shape, grad = _basis(delta, point)
        mass += np.kron(np.outer(shape, shape), np.eye(3)) / 8
        stiff += _elastic(box.wood, grad) / 8
    m = _assemble(mass * volume * density[:, None, None], cells, nodes.size)
    return m, _assemble(stiff * volume, cells, nodes.size)


def _bond(grid, nodes):
    base = nodes[:, 2] == nodes[:, 2].min()
    xy = grid.local(nodes[base, :2])
    z = nodes[base, 2, None]
    rows = vstack((-grid.rows(xy, 1).multiply(z),
                   -grid.rows(xy, 0, 1).multiply(z), grid.rows(xy)))
    fixed = np.flatnonzero(base)[:, None]*3 + np.arange(3)
    free = np.flatnonzero(~base)[:, None]*3 + np.arange(3)
    order = np.argsort(np.r_[fixed.T.ravel(), free.ravel()])
    return block_diag((rows, eye(free.size)), format="csr")[order]


def _patch(axis, center, width):
    """Integrate linear hats exactly over the bearing strip."""
    left, right = center - width/2, center + width/2
    require(axis[0] <= left and right <= axis[-1], "saddle load outside")
    span = np.diff(axis)
    x = np.clip((left-axis[:-1])/span, 0, 1)
    y = np.clip((right-axis[:-1])/span, 0, 1)
    w = (y-x)*span/width
    r = w * (x+y)/2
    return np.r_[w-r, 0.] + np.r_[0., r]


def _saddle(box, nodes):
    x, y, z = box.saddle
    require(np.isclose(z, nodes[:, 2].max()), "wrong bearing height")
    top = nodes[:, 2] == nodes[:, 2].max()
    width = box.masses[1].size[1]
    w = np.zeros(len(nodes))
    w[top] = 1
    for axis, center in enumerate((x, y)):
        a, i = np.unique(nodes[top, axis], return_inverse=True)
        w[top] *= _patch(a, center, width)[i]
    return np.kron(w, np.eye(3))


def solid(box, grid):
    nodes, cells, density = _elements(box, grid.h)
    m, k = _matrices(box, nodes, cells, density)
    transform = _bond(grid, nodes)
    saddle = _saddle(box, nodes) @ transform
    return transform.T @ m @ transform, transform.T @ k @ transform, saddle
