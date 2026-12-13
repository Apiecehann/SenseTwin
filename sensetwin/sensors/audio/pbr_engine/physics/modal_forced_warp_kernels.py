"""One-thread-per-mode FP64 forced-ZOH current-state channel kernel."""
from __future__ import annotations

import warp as wp


@wp.kernel(enable_backward=False, module="unique",
           module_options={"fuse_fp": False})
def forced_channels(
    coefficients: wp.array(dtype=wp.float64, ndim=2),
    forcing: wp.array(dtype=wp.float64, ndim=2),
    initial_q: wp.array(dtype=wp.float64, ndim=1),
    initial_v: wp.array(dtype=wp.float64, ndim=1),
    velocity: wp.array(dtype=wp.float64, ndim=2),
    accel: wp.array(dtype=wp.float64, ndim=2),
):
    """Recur one mode per thread; q and v remain in registers."""
    mode = wp.tid()
    q = initial_q[mode]
    v = initial_v[mode]
    a00 = coefficients[mode, 0]
    a01 = coefficients[mode, 1]
    a10 = coefficients[mode, 2]
    a11 = coefficients[mode, 3]
    input_q = coefficients[mode, 4]
    input_v = coefficients[mode, 5]
    omega = coefficients[mode, 6]
    gamma = coefficients[mode, 7]
    for sample in range(forcing.shape[1]):
        u = forcing[mode, sample]
        new_q = a00 * q + a01 * v + input_q * u
        new_v = a10 * q + a11 * v + input_v * u
        q = new_q
        v = new_v
        velocity[mode, sample] = v
        accel[mode, sample] = (
            u - wp.float64(2.0) * gamma * v - omega * omega * q) / omega
