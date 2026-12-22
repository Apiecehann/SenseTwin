"""Independent nodal check of the optional Trial 26 diagnostic."""

import os

import numpy as np
import pytest
from scipy.integrate import solve_ivp


@pytest.fixture(scope="module")
def bench():
    path = os.getenv("PBR_GRAPH_BENCH")
    if not path:
        pytest.skip("Set PBR_GRAPH_BENCH to the graph_bench library")
    from tests.sensors.pbr_engine import graph_bench_trials as trials
    return trials, trials.g.load(path)


def gradient(mesh, position):
    """Derivative of strain energy at a single instantaneous position."""
    slope = mesh.slopes(position)
    extra = np.sum(slope[:, 1:]**2, axis=1) / 2
    stress = slope.copy()
    stress[:, 0] = extra
    stress[:, 1:] *= (slope[:, 0] + extra)[:, None]
    stress *= (mesh.ea[mesh.owner] * mesh.h)[:, None]
    return mesh.k @ position + mesh.gradient.T @ stress.ravel()


def nodal(mesh, q, v, steps):
    n = mesh.ndof
    damping = mesh.resistance + np.diag(mesh.drag)

    def rhs(t, state):
        full = np.concatenate([state[:n], q[n:]])
        speed = state[n:-1]
        restoring = gradient(mesh, full)
        viscous = damping @ speed
        accel = -(restoring[:n] + viscous) / mesh.mass
        return np.r_[speed, accel, speed @ viscous]

    times = np.arange(1, steps + 1) / 48000
    ref = solve_ivp(
        rhs, (0, times[-1]), np.r_[q[:n], v, 0], method="DOP853",
        t_eval=times, rtol=1e-11, atol=1e-16,
    )
    assert ref.success
    return ref.y[:n].T, ref.y[n:-1].T, ref.y[-1]


def test_nodal(bench):
    t, lib = bench
    body, strings, q, v = t.build(2)
    mesh = t.g.Mesh(body, strings)
    a, b, c = nodal(mesh, q, v, 96)
    out = t.g.run(lib, body, strings, q, v, 96, 8, 0)
    errors = [t.relative(out[i], x) for i, x in enumerate((a, b, c))]
    print("nodal DOP853 relative L2 q v heat", errors)
    assert max(errors) < 1e-6
    assert np.all(np.diff(out[2]) >= 0)


@pytest.mark.parametrize("precision", [0, 1, 2])
def test_passive(bench, precision):
    t, lib = bench
    case = t.build(3)
    out = t.g.run(lib, *case, 480, 1, precision)
    assert t.audit(case, out) < 2e-5
    assert np.linalg.norm(out[3][:, 1:]) > 0


def test_slack(bench):
    t, lib = bench
    body, strings, q, v = t.build(1)
    q[len(body.omega)] = -0.002
    with pytest.raises(ValueError, match="tension"):
        t.g.run(lib, body, strings, q, v, 1, 1, 0)


def test_three_axis_reaction(bench):
    from dataclasses import replace
    t, lib = bench
    body, strings, q, v = t.build(1)
    wire, = strings
    nodes, velocity, _, force = t.g.run(lib, body, strings, q, v, 48, 1, 0)
    free = type(body)(np.zeros(3), np.zeros(3))
    local = t.g.Mesh(free, [replace(wire, bridge=np.eye(3))])
    m = len(body.omega)
    for x, speed, f in zip(nodes, velocity, force, strict=True):
        pos = np.r_[wire.bridge @ x[:m], x[m:], 0]
        rate = np.r_[wire.bridge @ speed[:m], speed[m:]]
        grad = gradient(local, pos)
        reaction = -grad[:3] - local.resistance[:3] @ rate
        np.testing.assert_allclose(f[0], reaction, atol=1e-12)
