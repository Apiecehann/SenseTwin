"""Device-side SDT time grid and causal Butterworth receiver."""
from __future__ import annotations

import warp as wp

_PI = wp.constant(wp.float64(3.141592653589793))


@wp.func
def _subdivisions(high: wp.float64, output: wp.float64) -> wp.float64:
    if wp.float64(12.0) * high <= output:
        return wp.float64(1.0)
    return wp.ceil(wp.float64(96.0) * high / output)


@wp.func
def _resolved(count: wp.float64, angle: wp.float64) -> bool:
    return count <= wp.float64(2147483647.0) and angle >= wp.float64(1.e-6)


@wp.func
def _frequency_range(modes: wp.array2d(dtype=wp.float64)) -> wp.vec2d:
    low = modes[0, 0]
    high = low
    for i in range(modes.shape[0]):
        low = wp.min(low, modes[i, 0])
        high = wp.max(high, modes[i, 0])
    return wp.vec2d(low, high)


@wp.func
def prepare_rate(modes: wp.array2d(dtype=wp.float64),
                 params: wp.array(dtype=wp.float64),
                 valid: wp.array(dtype=wp.bool)) -> wp.int32:
    if not valid[0]:
        return 0
    output = params[0]
    band = _frequency_range(modes)
    count = _subdivisions(band[1], output)
    rate = output * count
    angle = wp.float64(2.0) * _PI * band[0] / rate
    if not _resolved(count, angle):
        return 0
    params[0] = rate
    params[1] = wp.float64(1.0) - wp.exp(
        -wp.float64(1.0) / (wp.float64(0.004) * rate))
    params[10] = wp.pow(wp.float64(0.98), wp.float64(48000.0) / rate)
    return wp.int32(count)


@wp.func
def prepare_receiver(receiver: wp.array2d(dtype=wp.float64),
                     steps: wp.int32):
    g = wp.tan(_PI * wp.float64(0.42) / wp.float64(steps))
    for i in range(receiver.shape[0]):
        angle = (wp.float64(i) + wp.float64(0.5)) * _PI / wp.float64(48.0)
        q = wp.float64(0.5) / wp.cos(angle)
        k = wp.float64(1.0) / q
        a1 = wp.float64(1.0) / (wp.float64(1.0) + g * (g + k))
        receiver[i, 2] = a1
        receiver[i, 3] = g * a1
        receiver[i, 4] = g * (g * a1)


@wp.func
def receive(x: wp.float64, receiver: wp.array2d(dtype=wp.float64),
            steps: wp.int32) -> wp.float64:
    if steps == 1:
        return x
    y = x
    for i in range(receiver.shape[0]):
        v3 = y - receiver[i, 1]
        v1 = receiver[i, 2] * receiver[i, 0] + receiver[i, 3] * v3
        y = (receiver[i, 1] + receiver[i, 3] * receiver[i, 0]
             + receiver[i, 4] * v3)
        receiver[i, 0] = wp.float64(2.0) * v1 - receiver[i, 0]
        receiver[i, 1] = wp.float64(2.0) * y - receiver[i, 1]
    return y
