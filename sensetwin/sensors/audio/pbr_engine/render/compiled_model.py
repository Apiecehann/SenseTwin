"""Bind physical declarations to the native response compiler."""

from dataclasses import dataclass
from operator import index
from types import SimpleNamespace

import numpy as np

from ..physics.string_bridge import Load
from .native_batch import numeric


@dataclass(frozen=True)
class CompiledModel:
    count: int
    modes: int
    dof: int
    cavity: int
    poles: int
    whole: np.ndarray
    half: np.ndarray
    state: np.ndarray
    params: np.ndarray
    transform: np.ndarray
    audit: np.ndarray

    def coordinates(self, *, batch=None):
        """Recover physical coordinates from this instance's current state."""
        n = self.dof
        parts = self.transform, self.whole[3+2*n:3+5*n], self.state
        return numeric(201, [n, self.count], np.concatenate(parts),
                       2*n + self.state.size, batch=batch)


def _array(x, *shape):
    value = np.asarray(x)
    if value.shape != shape or not np.isrealobj(value):
        raise ValueError(f"expected real array of shape {shape}")
    return value


def _wire(w, m):
    props = (w.length_m, w.kg_per_m, w.preload_n, w.axial_rigidity_n,
             w.bending_nm2, w.decay_per_s, w.relaxation_s)
    return _array(props, 7), _array(w.bridge, 3, m)


def _air(inside, outside, m, c, p, ports):
    b = outside.state
    wall = coordinates = ()
    if inside is not None:
        a = inside.state
        modes = a.modes
        wall = (
            _array(modes.omega, c), _array(modes.area_m2, ports),
            _array(modes.pressure, ports, c), _array(inside.trace, ports, m),
        )
        coordinates = _array(a._x.real, c), _array(a._x.imag, c)
    return (
        *wall, _array(outside.trace, 1, m), _array(b.band_hz[-1]),
        _array(b._w, p), _array(b._d, p), _array(b._b, p, 1, 1),
        *coordinates, _array(b._x, p, 1), _array(b._v, p, 1),
        _array(b.radiated_j),
    )


def _sizes(spans, m, n, c, p):
    wires = sum(8 + 3*m + (2*r+4)*(r-1) for r in spans)
    damping = 2*m*m + (n-m)*(m+2)
    model = 3 + 5*n + damping + wires
    params = 3*n + m*m + 7 + (2+m)*c + m + 5*p
    state = len(spans) + 4 + 2*(c+p)
    audit = n + m + len(spans)*(5+3*m)
    return model, model, state, params, n*n, audit


def _initial(q, size):
    return np.zeros(size) if q is None else _array(q, size)


def _buffers(result, sizes):
    offset = 0
    for size in sizes:
        yield result[offset:offset+size]
        offset += size


def _dimensions(spans, n, c, p, ports):
    if not all(2 <= r <= 1366 for r in spans):
        raise ValueError("invalid string resolution")
    if not all((spans, n <= 4096, c <= 65536, p <= 512, ports <= 4096)):
        raise ValueError("unsupported response dimensions")


def compile_model(body, strings, pick, tip, loads, *, q=None, v=None,
                  batch=None):
    """Compile a whole and half step for one exterior port."""
    inside, outside = (None, *loads) if len(loads) == 1 else loads
    strings = tuple(strings)
    spans = tuple(index(w.spans) for w in strings)
    m = len(body.omega)
    n = m + 3*sum(r-1 for r in spans)
    c, ports = _cavity(inside)
    p = outside.state._w.size
    _dimensions(spans, n, c, p, ports)
    sizes = _sizes(spans, m, n, c, p)
    args = (m, len(spans), c, p, ports, index(pick.string),
            index(pick.node), *spans)
    blade = (pick.radius_m, pick.stiffness_n_m, pick.friction,
             pick.slip_m_s, pick.progressive_m, pick.damping_s_m)
    parts = [_array(body.omega, m), _array(body.decay_per_s, m)]
    for w in strings:
        parts.extend(_wire(w, m))
    parts.extend((_initial(q, n+len(spans)), _initial(v, n),
                  _array(tip, 3), _array(blade, 6)))
    parts.extend(_air(inside, outside, m, c, p, ports))
    packed = np.concatenate(parts, axis=None)
    result = numeric(200, args, packed, sum(sizes), batch=batch)
    return CompiledModel(len(spans), m, n, c, p, *_buffers(result, sizes))


def _cavity(inside):
    if inside is None:
        return 0, 0
    return inside.state._x.size, len(inside.state.modes.area_m2)


def _receiver_rows(distance, transfer):
    for d, h in zip(distance, transfer.T, strict=True):
        yield d
        yield h.real
        yield h.imag


def calibrate(data, paths, trace):
    """Build the exterior port and all receiver filters together."""
    n, r = len(data.hz), len(paths)
    z = np.asarray(data.force_impedance, complex)
    h = np.asarray(data.pressure_transfer, complex)
    if z.shape != (n, 1, 1) or h.shape != (n, r, 1):
        raise ValueError("invalid single-port response shape")
    distance = _array(paths, r, 1)
    parts = [_array(data.hz, n), z.real, z.imag]
    parts.extend(_receiver_rows(distance, h[:, :, 0]))
    result = numeric(330, [n, r], np.concatenate(parts, axis=None),
                     1537+6*r)
    p = int(result[0])
    w, d, b = result[1:1+3*p].reshape(3, p)
    state = SimpleNamespace(
        band_hz=data.hz, _w=w, _d=d, _b=b[:, None, None],
        _x=np.zeros((p, 1)), _v=np.zeros((p, 1)), radiated_j=0.,
    )
    return Load(state, trace), result[1537:].reshape(r, 6)
