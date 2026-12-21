"""Trial 26 local rotations. Build graph_bench with PBR_BUILD_GRAPH_BENCH."""

from ctypes import CDLL, c_int

import numpy as np

from sensetwin.sensors.audio.pbr_engine.physics.string_mesh import Mesh


def load(path):
    run = CDLL(str(path)).graph_run
    vector = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
    run.argtypes = [vector, vector, c_int, c_int, c_int, c_int, vector]
    return run


def basis(wire):
    n = wire.spans
    index = np.arange(1, n)
    sine = np.sin(np.pi / n * np.outer(index, index))
    return sine * np.sqrt(2 / (wire.length_m * wire.kg_per_m))


def wire_data(wire):
    n = wire.spans
    h = wire.length_m / n
    ea = wire.axial_rigidity_n
    tension = wire.preload_n
    bend = wire.bending_nm2 / h**3
    loss = wire.relaxation_s * tension / h
    shape = np.pad(basis(wire), ((1, 1), (0, 0)))
    diff = np.diff(shape, axis=0)
    flex = np.diff(diff, axis=0)
    lateral = tension / h * diff[-1] + bend * flex[-1]
    cross = np.stack([ea / h * diff[-1], lateral, lateral])
    end = tension / h + bend
    return (
        [n, h, ea, tension, loss], wire.bridge, diff.T / h, diff,
        cross, [ea / h, end, end], shape[-2],
    )


def transform(mesh, strings):
    u = np.eye(mesh.ndof)
    start = mesh.modes
    for wire in strings:
        stop = start + 3 * (wire.spans - 1)
        region = slice(start, stop)
        u[region, region] = np.kron(basis(wire), np.eye(3)).reshape(
            -1, wire.spans - 1, 3
        ).transpose(0, 2, 1).reshape(stop - start, -1)
        start = stop
    return u


def damping(mesh, u, dt):
    m = mesh.modes
    d = mesh.resistance + np.diag(mesh.drag)
    a = (dt / 8) * (u.T @ d @ u)
    body, cross = a[:m, :m], a[m:, :m]
    local = np.diag(a)[m:]
    inverse = 1 / (1 + local)
    schur = np.eye(m) + body - (cross.T * inverse) @ cross
    return body, cross, local, inverse, np.linalg.inv(schur)


def pack(body, strings, q, v, substeps):
    mesh = Mesh(body, strings)
    n, m = mesh.ndof, mesh.modes
    dt = 1 / (48000 * substeps)
    u = transform(mesh, strings)
    mass_map = u.T * mesh.mass
    omega = np.sqrt(np.diag(u.T @ mesh.k[:n, :n] @ u).copy())
    omega[:m] = body.omega
    scale = np.where(omega == 0, 1, omega)
    shear = np.where(omega == 0, dt / 4, np.tan(omega * dt / 4))
    assert np.shape(q) == (n + len(strings),) and not np.any(q[n:])
    assert np.shape(v) == (n,)
    fields = [
        [n, m, dt], shear, np.sin(omega * dt / 2), scale,
        scale * (mass_map @ q[:n]), mass_map @ v, *damping(mesh, u, dt),
    ]
    for wire in strings:
        fields.extend(wire_data(wire))
    return u, np.concatenate([np.ravel(x) for x in fields])


def execute(lib, packed, count, steps, substeps, precision):
    u, data = packed
    n = len(u)
    out = np.empty((steps, 2 * n + 1 + 3 * count))
    seconds = np.empty(1)
    if lib(data, out, count, steps, substeps, precision, seconds):
        raise ValueError("invalid state or nonpositive tension")
    if not np.isfinite(out).all():
        raise ValueError("nonfinite state")
    return out, seconds[0]


def unpack(u, out):
    n = len(u)
    q = out[:, :n] @ u.T
    v = out[:, n:2*n] @ u.T
    return q, v, out[:, 2*n], out[:, 2*n+1:].reshape(len(q), -1, 3)


def run(lib, body, strings, q, v, steps, substeps, precision):
    packed = pack(body, strings, q, v, substeps)
    out, _ = execute(lib, packed, len(strings), steps, substeps, precision)
    return unpack(packed[0], out)
