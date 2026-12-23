"""Direct Rayleigh integral and plane-wave transform of the Mindlin wall."""

from functools import lru_cache

import numpy as np
from scipy.special import roots_legendre, spherical_jn

from ...core.constants import C_AIR, RHO_AIR


def _transform(beta, order):
    n = np.arange(order + 1)
    values = spherical_jn(n, abs(beta[..., None]))
    return values * (1j * np.sign(beta[..., None]))**n


def _vertical(beta, order):
    values = _transform(beta, order)
    n = np.arange(order)
    lower = np.roll(values, 1, axis=-1)[..., :-1]
    # z in [0,1] multiplies the Legendre polynomial (essential clamp).
    raised = values[..., 1:] * (n + 1) + lower * n
    return .5 * (values[..., :-1] + raised / (2 * n + 1))


def far(aperture, block, frequencies, receivers):
    """Return absolute-phase gains before the native distance factor."""
    r = np.linalg.norm(receivers, axis=1)
    b = aperture.basis
    k = 2 * np.pi * frequencies[:, None] / C_AIR
    tx = _transform(k * receivers[:, 0] * b.width / (2 * r), b.order)
    tz = _vertical(k * receivers[:, 2] * b.height / (2 * r), b.order)
    modes = (aperture.modes @ block).T.reshape(-1, b.order, b.order)
    value = np.einsum("fdi,fij,fdj->fd", tx[..., :-1], modes, tz)
    scale = -.5j * RHO_AIR * frequencies[:, None] * b.area
    result = value * scale * np.exp(-1j * k * r) / r
    return result[:, :, None]


@lru_cache(maxsize=64)
def _axis(size, order):
    q, w = roots_legendre(size)
    phi = np.polynomial.legendre.legvander(q, order - 1)
    return q, phi * w[:, None]


def _integral(basis, k, point, coeff, extra):
    def axis(span):
        size = basis.order + int(np.ceil(k * span / np.pi)) + extra
        return _axis(16 * int(np.ceil(size / 16)), basis.order)

    x, left = axis(basis.width)
    z, right = axis(basis.height)
    horizontal = (x * basis.width / 2 - point[0])**2
    vertical = (z * basis.height / 2 - point[2])**2
    d = np.sqrt(horizontal[:, None] + point[1]**2 + vertical)
    field = (left @ coeff) @ (right * ((z + 1) / 2)[:, None]).T
    return np.sum(field / d * np.exp(-1j * k * (d - 1))) * basis.area / 4


def direct(aperture, block, frequencies, receiver):
    basis = aperture.basis
    result = []
    for hz, row in zip(frequencies, (aperture.modes @ block).T):
        k = 2 * np.pi * hz / C_AIR
        coeff = row.reshape(basis.order, basis.order)
        coarse = _integral(basis, k, receiver, coeff, 0)
        fine = _integral(basis, k, receiver, coeff, 16)
        if not np.isclose(coarse, fine, rtol=1.e-6, atol=1.e-12):
            raise ArithmeticError(f"unresolved wall quadrature at {hz} Hz")
        result.append(-.5j * RHO_AIR * hz * fine)
    return np.array(result)
