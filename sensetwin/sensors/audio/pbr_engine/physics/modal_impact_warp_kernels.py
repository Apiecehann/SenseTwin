"""One-thread-per-mode FP64 impact modal current-state channel kernel."""
from __future__ import annotations

import warp as wp


@wp.kernel(enable_backward=False, module="unique",
           module_options={"fuse_fp": False})
def impact_channels(
    modes: wp.array(dtype=wp.float64, ndim=2),
    drive: wp.array(dtype=wp.float64, ndim=2),
    seating: wp.array(dtype=wp.float64, ndim=1),
    velocity: wp.array(dtype=wp.float64, ndim=2),
    accel: wp.array(dtype=wp.float64, ndim=2),
    sample_rate: wp.float64,
):
    """Recur one mode per thread; state and time remain in registers."""
    mode = wp.tid()
    hz = modes[mode, 0]
    rt60 = modes[mode, 1]
    omega = wp.float64(6.283185307179586) * hz
    gamma = wp.log(wp.float64(1000.0)) / rt60
    angle = omega / sample_rate
    radius = wp.exp(-gamma / sample_rate)
    pole_real = radius * wp.cos(angle)
    pole_imag = radius * wp.sin(angle)
    damp_ratio = gamma / omega
    state_real = wp.float64(0.0)
    state_imag = wp.float64(0.0)
    for sample in range(drive.shape[1]):
        decay = seating[sample]
        drive_value = drive[mode, sample]
        next_real = (pole_real * state_real
                     - pole_imag * state_imag) * decay + drive_value
        next_imag = (pole_real * state_imag
                     + pole_imag * state_real) * decay
        state_real = next_real
        state_imag = next_imag
        velocity[mode, sample] = state_real - damp_ratio * state_imag
        term = wp.float64(-2.0) * damp_ratio * state_real
        one = wp.float64(1.0)
        term -= (one - damp_ratio * damp_ratio) * state_imag
        accel[mode, sample] = term
