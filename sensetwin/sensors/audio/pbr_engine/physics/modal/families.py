"""One-dimensional response probes for scalar constitutive families."""

import numpy as np
from scipy.special import jn_zeros

from .convergence import spectral


def series(frequencies, power, first=1):
    def trial(count):
        order = np.arange(first, first + count)
        return order, frequencies(order), order ** (-.5 * power)

    return spectral(trial)


def rod_orders(length, diameter):
    def frequencies(order):
        k = (order + .5) * np.pi / length
        return k**2 / np.hypot(1, k * diameter / 4)

    return series(frequencies, 1)


def tread_orders(length, thickness, poisson):
    def frequencies(order):
        k = (order + .5) * np.pi / length
        thin = (k * thickness)**2 / 12
        return k**2 * thickness / np.sqrt(12 * (1 + thin * factor))

    factor = 1 + 2 * (1 + poisson) / (5 / 6)
    bending = series(frequencies, 2)
    surface = series(lambda n: n, 2)
    return max((bending, surface), key=len)


def sphere_orders():
    return series(lambda n: np.sqrt((n - 1) * (n + 2)), 1, first=2)


def pad_modes(mat, dims):
    """Quarter-wave slow compression along the effective drainage path."""
    a, b, depth = dims
    drainage = np.sqrt(depth * np.sqrt(a * b / np.pi))
    slow = mat.wave_speed_m_s * np.sqrt(1 - mat.porosity_fibrous)
    orders = series(lambda n: 2 * n - 1, 2)
    odd = 2 * orders - 1
    # Project a uniformly distributed depth load onto normalized sines.
    weights = 8 / (np.pi * odd)**2
    return slow * odd / (4 * drainage), weights


def loaded_modes(mat, depth, area, load_depth, modulus, nu, mass):
    compliance = depth * (1 - mat.poisson**2) / mat.contact_modulus_pa
    compliance += load_depth * (1 - nu**2) / modulus
    areal = mass / area
    areal += mat.density_kg_m3 * depth / 3
    shear = mat.contact_modulus_pa / (2 * (1 + mat.poisson))
    coefficient = shear * depth * np.pi / (3 * area)

    def trial(count):
        roots = np.r_[0., jn_zeros(1, count - 1)]
        k = 1 / compliance + coefficient * roots**2
        hz = np.sqrt(k / areal) / (2 * np.pi)
        # Parabolic pressure 2(1-r^2) against J0(k r)/J0(k).
        trace = np.r_[1., -8 / roots[1:]**2]
        return (hz, areal * area, trace**2), hz, trace

    return spectral(trial)


def block_orders(length, gyration, modulus, shear):
    def frequencies(n):
        k = (n + .5) * np.pi / length
        factor = 1 + modulus / (5 / 6 * shear)
        return k**2 / np.sqrt(1 + (k * gyration)**2 * factor)

    # The member transit response is inversely proportional to wave
    # number once a wavelength fits across the section.
    def trial(count):
        orders = np.arange(1, count + 1)
        kh = np.pi * (orders + .5) * gyration / length
        return orders, frequencies(orders), 1 / np.hypot(1, kh)

    return spectral(trial)
