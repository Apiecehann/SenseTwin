"""Analytic fixed-end limits in SI units, independent of the mesh."""

import numpy as np

from .string_reference_case import EI, L, MU, T


def omega(mode, bending=EI, tension=T):
    """Angular frequency for integer half-wave count."""
    k = np.asarray(mode) * np.pi / L
    return k * np.sqrt((tension + bending*k*k) / MU)


def free(mode, t, q0=1., v0=0., bending=EI, tension=T):
    """Free displacement and velocity amplitudes in the sine basis."""
    w = omega(mode, bending, tension)
    c, s = np.cos(w*t), np.sin(w*t)
    return q0*c + v0*s/w, v0*c - q0*w*s


def dalembert(x, t, profile):
    """Ideal zero-velocity start with odd periodic extension."""
    def reflected(position):
        offset = position % (2*L) - L
        return -np.sign(offset) * profile(L - abs(offset))

    distance = np.sqrt(T / MU) * t
    return (reflected(x - distance) + reflected(x + distance)) / 2


def _dirichlet(k, left, right):
    # Green kernel for -d²/dx² + k² using scaled hyperbolic sines.
    a = np.expm1(-2*k*left)
    b = np.expm1(-2*k*(L-right))
    return -a*b*np.exp(k*(left-right)) / (2*k*np.expm1(-2*k*L))


def green(x, source, s):
    """Pinned displacement per point force at real Laplace frequency s.

    Factor EI*d⁴ - T*d² + MU*s² into Dirichlet operators. Their difference
    cancels the derivative jump and imposes zero bending moment at both ends.
    """
    disc = T*T - 4*EI*MU*s*s
    if min(s, disc) <= 0:
        raise ValueError("use positive s with distinct real spatial roots")
    root = np.sqrt(disc)
    slow = np.sqrt(2*MU*s*s / (T + root))
    fast = np.sqrt((T + root) / (2*EI))
    left = np.minimum(x, source)
    right = np.maximum(x, source)
    return (_dirichlet(slow, left, right)
            - _dirichlet(fast, left, right)) / root
