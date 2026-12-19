"""First-order Ritz displacement fields on a homogeneous solid ball."""

import numpy as np


def _strain_basis():
    # Symmetric, Frobenius-orthonormal gradients. Last is dilation.
    axes = np.eye(3)
    pairs = np.roll(axes, 1, axis=0)
    shear = axes[:, :, None] * pairs[:, None, :]
    return np.array([
        *(shear + shear.transpose(0, 2, 1)) / np.sqrt(2),
        np.diag([1, -1, 0]) / np.sqrt(2),
        np.diag([1, 1, -2]) / np.sqrt(6),
        axes / np.sqrt(3),
    ])


_STRAIN = _strain_basis()


def displacement(unit_point):
    """Rows for translation, rim rotation and strain displacement."""
    axes = np.eye(3)
    return np.vstack((axes, np.cross(axes, unit_point),
                      _STRAIN @ unit_point))


def normal_shape(index, unit_points):
    """Normal displacement at one or many unit radius locations."""
    if index < 3:
        return unit_points[..., index]
    if index < 6:
        return np.zeros(unit_points.shape[:-1])
    return np.einsum("...i,ij,...j->...", unit_points, _STRAIN[index - 6],
                     unit_points)


def surface(point, radius):
    unit = np.asarray(point) / radius
    if not np.isclose(np.linalg.norm(unit), 1., rtol=1.e-7, atol=0.):
        raise ValueError("expected a point on the sphere")
    return unit
