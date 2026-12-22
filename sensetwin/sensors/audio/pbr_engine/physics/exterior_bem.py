"""Constant triangular elements for exterior Helmholtz radiation."""
import numpy as np

from ..core.numeric import numeric

from ..core.constants import C_AIR, RHO_AIR
from .exterior import Exterior, frequencies, require
from .exterior_mesh import boundary


def _self_term(mesh, ik):
    # Split each panel into a fan about its centroid. Radial integration
    # cancels the Green singularity and leaves a smooth edge integral.
    t = mesh.triangles
    nodes, weights = np.polynomial.legendre.leggauss(16)
    u = (1 + nodes[:, None]) / 2
    delta = t - t.mean(axis=1, keepdims=True)
    edges = np.roll(t, -1, axis=1) - t
    ray = delta[:, :, None] + edges[:, :, None] * u
    r = np.linalg.norm(ray, axis=-1)
    value = -np.expm1(-ik * r) / (ik * r**2)
    return (value @ weights).mean(axis=1) * mesh.area


def _integrals(mesh, ik, mirror):
    t = mesh.triangles
    center = t.mean(axis=1)
    obs = np.vstack((center, mesh.receivers))
    nodes = (center[:, None] + t) / 2
    delta = obs[:, None, None] - nodes * mirror
    r = np.linalg.norm(delta, axis=-1)
    dot = np.einsum("ijtd,jd->ijt", delta, mesh.normal * mirror)
    g = np.exp(-ik * r) / r
    single = g.mean(axis=2) * mesh.area
    double = (g * (1 + ik * r) * dot / r**2).mean(axis=2)
    return single, double * mesh.area


def _operators(mesh, ik):
    s, d = _integrals(mesh, ik, 1)
    np.fill_diagonal(s, _self_term(mesh, ik))
    np.fill_diagonal(d, 0)
    if mesh.wall:
        image_s, image_d = _integrals(mesh, ik, [-1, 1, 1])
        s += image_s
        d += image_d
    return s / (4 * np.pi), d / (4 * np.pi)


def _solve(matrix, rhs):
    data = np.concatenate([part.ravel() for part in
                           (matrix.real, matrix.imag, rhs.real, rhs.imag)])
    raw = numeric(742, rhs.shape, data, 1 + 2 * rhs.size)
    require(raw[0] > 1e-4, "ill-conditioned Helmholtz equation")
    real, imag = raw[1:].reshape(2, *rhs.shape)
    return real + 1j * imag


def _resistance(mesh, k):
    # The regular real kernel admits identical test and trial quadrature.
    # This retains the coherent power even close to a cancellation null.
    t = mesh.triangles
    points = ((t.mean(axis=1, keepdims=True) + t) / 2).reshape(-1, 3)
    weights = np.repeat(mesh.area[:, None] * mesh.basis / 3, 3, axis=0)

    def gram(mirror):
        n, m = weights.shape
        data = np.concatenate((points.ravel(), weights.ravel()))
        return numeric(743, [n, m, k, mirror], data, m*m).reshape(m, m)

    result = gram(1)
    if mesh.wall:
        result += gram(-1)
    return RHO_AIR * C_AIR * k**2 / (2 * np.pi) * result


def _reaction(z):
    require(np.isfinite(z).all(), "invalid impedance")
    require(np.linalg.norm(z - z.T) <= 0.03 * np.linalg.norm(z),
            "refine mesh for reciprocity")
    symmetric = (z + z.T) / 2
    require(np.linalg.eigvalsh(symmetric.real).min() >= 0,
            "nonpassive radiation, refine mesh")
    return symmetric


def _sample(mesh, hz):
    iw = 2j * np.pi * hz
    s, d = _operators(mesh, iw / C_AIR)
    n = len(mesh.area)
    incident = iw * RHO_AIR * (s @ mesh.basis)
    if mesh.planar:
        face, field = 2 * incident[:n], 2 * incident[n:]
    else:
        face = _solve(0.5 * np.eye(n) - d[:n], incident[:n])
        field = incident[n:] + d[n:] @ face
    load = mesh.basis.T @ (mesh.area[:, None] * face)
    if mesh.planar:
        load.real = _resistance(mesh, iw.imag / C_AIR)
    return _reaction(load), field


def exterior_bem(hz, triangles_m, ports, receivers_m, *,
                 planar=False, rigid_x0=False):
    """Outward triangles, optional z=0 baffle and x=0 rigid side wall."""
    f = frequencies(hz)
    mesh = boundary(triangles_m, ports, receivers_m, planar, rigid_x0)
    require(mesh.size * f.max() <= C_AIR / 8, "unresolved wavelength")
    samples = [_sample(mesh, value) for value in f]
    z, h = zip(*samples)
    return Exterior(f, mesh.area @ mesh.basis, np.stack(z), np.stack(h))
