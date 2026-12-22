"""Pack the shared mass and stiffness eigenproblem."""

from ..core.numeric import numeric


def modes(stiffness, mass):
    n = len(mass)
    raw = numeric(747, [n], (stiffness, mass), n * (n + 1))
    return raw[:n], raw[n:].reshape(n, n)
