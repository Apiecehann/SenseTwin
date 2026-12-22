"""Pack graph coordinate arrays for the shared native ABI."""
import numpy as np


def run(operation, params, size, *blocks):
    from ...core.numeric import numeric

    data = np.concatenate([np.ravel(block) for block in blocks])
    return numeric(operation, params, data, size)


def project(left, right):
    n, m = left.shape
    if right.shape[0] != n:
        raise ValueError("Mismatched projection coordinates")
    k = right.shape[1]
    if not m*k:
        return np.empty((m, k))
    return run(503, [n, m, k], m*k, left, right).reshape(m, k)


def assembled(components, junction):
    n = junction.M.shape[0]
    params = [n]
    data = [junction.M, junction.K, junction.D]
    for part in components:
        params.extend([part.M.shape[0], part.damping_matrix is not None])
        damping = part.damping_matrix
        if damping is None:
            damping = part.damping_eta
        data.extend([part.M, part.K, damping])
    return run(504, params, 3*n*n, *data).reshape(3, n, n)


def modal_outputs(vectors, damping, frequencies, mean_square):
    from ...core.constants import AIR_IMPEDANCE

    n, k = vectors.shape
    if not k:
        return np.empty((4, 0))
    return run(505, [n, k, AIR_IMPEDANCE], 4*k, vectors, damping,
               frequencies, mean_square).reshape(4, k)


def combine(*blocks, normalize=False, weights=None):
    if weights is None:
        weights = [(1, 1), (-1, 1)]
    params = [normalize, *np.ravel(weights)]
    shape = blocks[0].shape
    return run(506, params, blocks[0].size, *blocks).reshape(shape)


def energy(direction, stiffness, damping, weight=1, divisor=1,
           mass=0, volume=0):
    from ...core.constants import RHO_AIR, C_AIR

    n, channels = direction.shape
    params = [n, channels, mass or 0, stiffness or 0, damping or 0,
              weight, divisor, volume, RHO_AIR, C_AIR]
    return run(507, params, 3*n*n, direction).reshape(3, n, n)


def accumulate(out, matrices):
    blocks = np.asarray([out.M, out.K, out.D])
    out.M, out.K, out.D = combine(
        blocks, matrices, weights=[(1, 1), (1, 1)])
