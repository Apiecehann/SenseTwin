"""One CUDA thread per DG endpoint, with adjacent traces in global memory."""
import warp as wp

from ..core.constants import AIR_IMPEDANCE, C_AIR
from .shared_air_mesh import FLOW, OPEN


C = wp.constant(wp.float64(C_AIR))
Z = wp.constant(wp.float64(AIR_IMPEDANCE))
HALF = wp.constant(wp.float64(0.5))
STRIPES = 256
Field = wp.array(dtype=wp.vec4d)
Scalars = wp.array(dtype=wp.float64)
Indices = wp.array(dtype=wp.int32)


@wp.kernel
def gather(q: Field, ids: Indices, out: Field):
    i = wp.tid()
    out[i] = q[ids[i]]


@wp.kernel
def push(q: Field, ids: Indices, delta: wp.array(dtype=wp.vec3d)):
    i = wp.tid()
    u = delta[i]
    q[ids[i]] += wp.vec4d(wp.float64(0), u[0], u[1], u[2])


@wp.func
def _incoming(q: Field, i: int, neighbor: int, j: int, n: wp.float64,
              tag: int, target: wp.float64):
    if tag == FLOW:
        return q[neighbor][0] + n * q[neighbor][j]
    if tag == OPEN:
        return wp.float64(0)
    return q[i][0] - n * q[i][j] + target + target


@wp.func
def _tangents(q: wp.vec4d, j: int):
    v = q
    v[0] = wp.float64(0)
    v[j] = wp.float64(0)
    return v


@wp.func
def _boundary(book: Scalars, i: int, count: int, tag: int,
              area: wp.float64,
              p: wp.float64, target: wp.float64, w: wp.float64,
              tangents: wp.vec4d):
    if tag == OPEN:
        book[count + i] += area * p * p / Z
        return
    if tag >= 0:
        port = 6 * count + tag * 4
        book[port] += area * p
        book[port + 1] += area
        book[port + 2] += area * p * target / Z
        book[port + 3] += area * p * w
    energy = p * p + target * target + wp.dot(tangents, tangents)
    book[i] += area * p * target / Z
    book[3 * count + i] += area * p * w
    swept = -HALF * area * w * energy / (Z * C)
    book[4 * count + i] += swept


@wp.func
def _axis(q: Field, i: int, j: int, stride: int, tag: int,
          geometry: wp.vec4d, area: wp.float64, drive: Scalars,
          base: int, ports: Indices, book: Scalars):
    # Even endpoints face inward along the positive axis.
    offset = 1 - 2 * ((i // stride) % 2)
    n = wp.float64(offset)
    neighbor = i - offset * stride
    length, w, mean = geometry[0], geometry[1], geometry[2]
    slope = (q[i + offset * stride] - q[i]) * n / length
    rate = mean * slope
    rate[0] -= C * slope[j]
    rate[j] -= C * slope[0]
    target = Z * w
    if tag >= 0:
        target += Z * drive[base + ports[tag]]
    incoming = _incoming(q, i, neighbor, j, n, tag, target)
    jump = incoming - q[i][0] - n * q[i][j]
    correction = (C - w) * jump / length
    rate[0] += correction
    rate[j] += n * correction
    loss = (C - w) * jump * jump
    if tag == FLOW:
        delta = _tangents(q[neighbor] - q[i], j)
        useful = wp.max(-w - w, wp.float64(0))
        rate += delta * (useful / length)
        loss += useful * wp.dot(delta, delta)
    else:
        p = q[i][0] + HALF * jump
        _boundary(book, i, q.shape[0], tag, area, p, target, w,
                  _tangents(q[i], j))
    return rate, area * loss


@wp.func
def _geometry(i: int, shape: wp.vec3i, grid: Field, base: int):
    x = i // (shape[1] * shape[2])
    y = (i // shape[2]) % shape[1]
    z = i % shape[2]
    return (grid[base + x], grid[base + shape[0] + y],
            grid[base + shape[0] + shape[1] + z])


@wp.func
def _energy(q: wp.vec4d, volume: wp.float64):
    return wp.dot(q, q) * volume / (wp.float64(16) * Z * C)


@wp.kernel
def energy(q: Field, shape: wp.vec3i, grid: Field, book: Scalars):
    i = wp.tid()
    x, y, z = _geometry(i, shape, grid, 0)
    book[i] = _energy(q[i], x[0] * y[0] * z[0])


@wp.kernel
def stage(q0: Field, q: Field, out: Field, accum: Field,
          shape: wp.vec3i, tags: wp.array(dtype=wp.vec3i),
          grid: Field, start: int, drive: Scalars, base: int,
          book: Scalars, weight: wp.float64, step: wp.float64,
          last: int, ports: Indices):
    i = wp.tid()
    x, y, z = _geometry(i, shape, grid, start)
    tag = tags[i]
    scale = weight * HALF * HALF
    a, ax = _axis(q, i, 1, shape[1] * shape[2], tag[0], x,
                  scale * y[0] * z[0], drive, base, ports, book)
    b, by = _axis(q, i, 2, shape[2], tag[1], y,
                  scale * x[0] * z[0], drive, base, ports, book)
    c, cz = _axis(q, i, 3, 1, tag[2], z,
                  scale * x[0] * y[0], drive, base, ports, book)
    loss = (ax + by + cz) / (wp.float64(4) * Z * C)
    book[2 * q.shape[0] + i] += loss
    rate = a + b + c
    accum[i] += weight * rate
    if last == 1:
        result = q0[i] + step * accum[i]
        out[i] = result
        volume = x[0] * y[0] * z[0]
        book[5 * q.shape[0] + i] = _energy(result, volume)
    else:
        out[i] = q0[i] + step * rate


@wp.kernel
def reduce_book(book: Scalars, count: int, sums: Scalars):
    # One owner per strided subtotal gives identical sums on replay.
    i = wp.tid()
    offset = (i // STRIPES) * count
    value = wp.float64(0)
    for j in range(i % STRIPES, count, STRIPES):
        value += book[offset + j]
    sums[i] = value


@wp.kernel
def reduce_ports(book: Scalars, count: int, offsets: Indices,
                 sums: Scalars):
    i = wp.tid()
    port = i // 4
    value = wp.float64(0)
    for j in range(offsets[port], offsets[port + 1]):
        value += book[count * 6 + j * 4 + i % 4]
    sums[STRIPES * 6 + i] = value


@wp.func
def _peak(a: wp.vec4d, b: wp.vec4d, floor: wp.float64, rel: wp.float64,
          peak: Scalars):
    value = wp.float64(0)
    for j in range(4):
        scale = wp.max(wp.abs(a[j]), wp.abs(b[j]))
        ratio = wp.abs(a[j] - b[j]) / (floor + rel * scale)
        value = wp.max(value, ratio)
    wp.atomic_max(peak, 0, value)


@wp.kernel
def node_error(a: Field, b: Field, floor: wp.float64, rel: wp.float64,
               peak: Scalars):
    i = wp.tid()
    _peak(a[i], b[i], floor, rel, peak)


@wp.func
def _interpolate(q: Field, shape: wp.vec3i, x: wp.vec4d, y: wp.vec4d,
                 z: wp.vec4d, k: int):
    value = wp.vec4d()
    for j in range(8):
        u, v, w = j // 4, (j // 2) % 2, j % 2
        row = (int(x[k]) + u) * shape[1] + int(y[k]) + v
        index = row * shape[2] + int(z[k]) + w
        weight = wp.abs(wp.float64(1 - u) - x[k + 1])
        weight *= wp.abs(wp.float64(1 - v) - y[k + 1])
        weight *= wp.abs(wp.float64(1 - w) - z[k + 1])
        value += q[index] * weight
    return value


@wp.kernel
def spatial_error(a: Field, b: Field, floor: wp.float64, rel: wp.float64,
                  peak: Scalars, pairs: Field, coarse: wp.vec3i,
                  fine: wp.vec3i):
    x, y, z = _geometry(wp.tid(), fine, pairs, 0)
    low = _interpolate(a, coarse, x, y, z, 0)
    high = _interpolate(b, fine, x, y, z, 2)
    _peak(low, high, floor, rel, peak)
