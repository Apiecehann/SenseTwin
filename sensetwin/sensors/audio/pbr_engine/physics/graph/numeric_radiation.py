"""Complex graph projection buffers for native radiation jobs."""
import numpy as np

from ...core.constants import AIR_IMPEDANCE, C_AIR
from .numeric import run


def _packed(values):
    return np.ascontiguousarray(values, dtype=np.complex128).view(float)


def _speed(phase):
    return C_AIR if phase else 0.


def project(block, frequencies, gains, distance=1., phase=False):
    n, f = block.shape
    d = gains.shape[1]
    if not f*d:
        return np.empty((f, d), complex), np.empty((f, d), bool)
    if gains.shape != (f, d, n):
        raise ValueError("Invalid coordinate gain dimensions")
    params = [n, f, d, _speed(phase), distance]
    result = run(509, params, 3*f*d, frequencies,
                 _packed(block.T), _packed(gains)).reshape(f, d, 3)
    values = result[:, :, :2].view(complex)[:, :, 0]
    return values, result[:, :, 2].astype(bool)


def coherent(parts):
    shape = parts[0].shape
    blocks = [_packed(np.broadcast_to(part, shape)) for part in parts]
    size = blocks[0].size
    if not size:
        return np.empty(shape, complex)
    return run(510, [len(parts)], size, *blocks).view(complex).reshape(shape)


def power(weights, totals):
    if not totals.size:
        return np.empty(totals.shape[1])
    return run(511, [len(weights)], totals.shape[1], weights, _packed(totals))


def receivers(faces, frequencies, directions):
    dims = [(tuple(face.dims[:2]) * 2)[:2] for face in faces
            if face is not None]
    coords = np.asarray(directions)
    params = [len(frequencies), len(dims), C_AIR]
    data = run(512, params, 1+coords.size, frequencies, dims, coords)
    return float(data[0]), data[1:].reshape(coords.shape)


def amplitude(resistance):
    if not resistance.size:
        return np.empty_like(resistance)
    try:
        return run(513, [AIR_IMPEDANCE], resistance.size, resistance)
    except ValueError as exc:
        raise ValueError("Radiation resistance must be nonnegative") from exc
