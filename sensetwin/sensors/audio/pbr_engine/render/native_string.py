"""Prepare and commit one native, coupled single-string trajectory."""

import ctypes
from functools import lru_cache
import os

import numpy as np

from ..core.constants import SR
from ..physics.string_bridge import Interval
from ..physics.string_mesh import require
from ..physics.string_pick import Pick
from .native_batch import NativeBatch, PbrJobKind, make_job

DT = 1 / SR


@lru_cache(maxsize=2)
def _library(explicit):
    if not explicit:
        from scripts.build_native import library_path
        from sensetwin.paths import REPO_ROOT

        explicit = library_path(REPO_ROOT / "build/native", "pbr_principled")
    batch = NativeBatch(ctypes.CDLL(str(explicit)))
    try:
        batch.run([make_job(PbrJobKind.STRING, sample_rate=SR)])
    except ValueError:
        # Older ABI v2 libraries reject the appended kind.
        return None
    return batch


def _batch():
    explicit = (os.getenv("PBR_NATIVE_LIB")
                or os.getenv("SENSETWIN_PBR_SDT_LIBRARY"))
    try:
        return _library(explicit)
    except (OSError, AttributeError):
        if explicit:
            raise
        return None


def _supported(state):
    b = state.bridge
    if len(b.loads) != 2:
        return False
    inside, outside = b.loads
    return all((
        type(b.pick) is Pick,
        len(b.mesh.preload) == 1,
        b.mesh.ndof <= 96,
        state.field._shape == (1, 1),
        state.field._paths[0][2] <= SR,
        0 < inside.state._x.size <= 256,
        inside.state._x.ndim == 1,
        outside.state._w.size <= 512,
    ))


def _factor(matrix, legacy):
    if legacy:
        return np.linalg.cholesky(matrix)
    scale = 10.0 ** np.rint(0.5 * np.log10(matrix.diagonal()))
    balanced = matrix / scale[:, None] / scale
    # Restore SI rows so the native triangular solves keep their inputs.
    return scale[:, None] * np.linalg.cholesky(balanced)


def _model(b, legacy):
    mesh = b.mesh
    n, m = mesh.ndof, mesh.modes
    p = b.pick
    blade = (p.radius_m, p.stiffness_n_m, p.friction, p.slip_m_s,
             p.progressive_m, p.damping_s_m)
    ports = b._ports(DT)
    matrix, _ = b._system(DT, b.q[n:], ports)
    order = np.roll(np.arange(n), -m)
    lower = _factor(matrix[np.ix_(order, order)], legacy)
    wire = (mesh.preload[0], mesh.ea[0], mesh.h[0])
    return (blade, wire, mesh.k, mesh.gradient, mesh.resistance,
            np.tril(lower, -1), lower.diagonal(), mesh.drag,
            2 * mesh.mass / DT, *_air(b, ports))


def _air(b, ports):
    cavity, exterior = (load.state for load in b.loads)
    phase, gain = cavity._rotation(DT)
    modes = cavity.modes
    transform = modes.area_m2[:, None] * modes.pressure
    coupling = (transform * gain).T @ ports[0][0]
    half_k = (DT / 2) * exterior._w**2
    denom = 1 + (DT / 2) * (exterior._d + half_k)
    trace, _, impedance = ports[1]
    return (phase.real, phase.imag, coupling, trace, impedance,
            exterior._b, half_k, denom, (DT / 2) / denom, exterior._d)


def _coordinates(b):
    cavity, exterior = (load.state for load in b.loads)
    return (b.q, b.v, b.tip, cavity._x.real, cavity._x.imag,
            exterior._x, exterior._v)


def _job(b, nuts, tips, legacy=False):
    cavity, exterior = (load.state for load in b.loads)
    coordinates = _coordinates(b)
    size = 1 + sum(x.size for x in coordinates)
    result = np.empty(size + len(nuts) * (11 + b.mesh.modes))
    parts = (*_model(b, legacy), *coordinates, exterior.radiated_j,
             np.column_stack((nuts, tips)))
    job = make_job(
        PbrJobKind.STRING, sample_rate=SR,
        input=np.concatenate(parts, axis=None), result=result,
        inputs=sum(np.size(x) for x in parts), outputs=result.size,
        modes=b.mesh.modes, spans=len(b.mesh.h), air=cavity._x.size,
        poles=exterior._w.size, node=b.pick.node, samples=len(nuts),
    )
    return job, result[:size], result[size:].reshape(len(nuts), -1)


def _commit(b, terminal):
    offset = 0
    for x in _coordinates(b):
        x[...] = terminal[offset:offset+x.size].reshape(x.shape)
        offset += x.size
    b.loads[-1].state.radiated_j = float(terminal[-1])


def _interval(row):
    return Interval(row[:3], row[3:4], row[4:-7], *row[-7:-3],
                    tuple(row[-3:-1]))


def _pressure(field, speeds):
    # Sum emissions in chronological order, including prior blocks.
    _, _, delay, taps = field._paths[0]
    start = field._sample
    end = start + len(speeds)
    frame = np.zeros(len(speeds) + delay + len(taps))
    for sample, value in field._pending.items():
        frame[sample - start] = value[0]
    for j in reversed(range(len(taps))):
        offset = delay + j
        frame[offset:offset + len(speeds)] += taps[j] * speeds
    field._sample = end
    field._pending = {
        start + i: frame[i:i+1].copy()
        for i in range(len(speeds), len(frame) - 1)
    }
    require(np.isfinite(frame).all(), "nonfinite receiver field")
    return frame[:len(speeds), None]


def _submit(batch, job):
    try:
        batch.run([job])
    except RuntimeError as exc:
        raise ValueError("invalid string solve, slack or pick step") from exc


def run(state, nuts, tips):
    if not _supported(state):
        return None
    batch = _batch()
    if batch is None:
        return None
    job, terminal, rows = _job(state.bridge, nuts, tips, state.legacy_factor)
    _submit(batch, job)
    _commit(state.bridge, terminal)
    state.sample += len(nuts)
    return _pressure(state.field, rows[:, -1]), tuple(map(_interval, rows))
