"""Reference checks for the shared saddle and connected pressure field."""

import numpy as np
import pytest
from scipy.sparse.linalg import eigsh

from sensetwin.envs.sim2real_bench.aud05_graph import (
    adaptive_box, continuous_box, geometry,
)
from sensetwin.envs.sim2real_bench.aud05_body import BACK
from sensetwin.envs.sim2real_bench.aud05_sensing import (
    ORIGIN, speaking_segment,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph.soundbox_ritz import (
    Plates,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph.soundbox_solid import (
    _bond, _elements, _matrices, _saddle,
)


@pytest.fixture(scope="module")
def domain():
    return continuous_box(cells=8, margin=.026)


def test_solid_mass_and_moment():
    box = geometry()
    grid = Plates(box, 12).grid
    nodes, cells, rho = _elements(box, grid.h)
    mass, stiffness = _matrices(box, nodes, cells, rho)
    foot, cap = box.masses
    overlap = (foot.center[2] + foot.size[2]/2
               - cap.center[2] + cap.size[2]/2)
    displaced = overlap * np.prod(cap.size[:2])
    expected = foot.density * (np.prod(foot.size)-displaced)
    expected += cap.density * np.prod(cap.size)
    assert mass.sum()/3 == pytest.approx(expected, rel=1e-12)
    spin = np.array([.2, .35, 0.])
    field = np.cross(spin, nodes)
    base = nodes[:, 2] == nodes[:, 2].min()
    axis = (np.arange(grid.n+3)-1-grid.n/2)*grid.h
    x, y = axis + grid.origin[0], axis + grid.origin[1]
    w = spin[0]*y - spin[1]*x[:, None]
    q = np.r_[w.ravel(), field[~base].ravel()]
    rigid = _bond(grid, nodes) @ q
    np.testing.assert_allclose(rigid, field.ravel(), atol=1e-15)
    assert np.linalg.norm(stiffness @ rigid) < 1e-7
    force = np.array([5., -4., 3.])
    work = rigid @ (_saddle(box, nodes).T @ force)
    assert work == pytest.approx(spin @ np.cross(box.saddle, force))


def test_modes_and_saddle(domain):
    b = domain.structure
    f, modes = eigsh(b.stiffness, k=4, M=b.mass, sigma=0.,
                     v0=np.random.default_rng(1).normal(size=len(b.scale)))
    assert np.all(f > 0)
    gram = modes.T @ (b.mass @ modes)
    np.testing.assert_allclose(gram, np.eye(4), atol=1e-9)
    full = np.zeros((len(b.active), 4))
    full[b.active] = modes * b.scale[:, None]
    top, back, rest = np.split(full, [b.grid.size, b.grid.size*2])
    assert np.linalg.norm(top-back) > 0
    count = b.rib.count * len(b.rib.wave)
    assert np.linalg.norm(rest[:count]) > 0
    assert np.linalg.norm(rest[count:]) > 0
    c = b.compliance()
    np.testing.assert_allclose(c, c.T, atol=1e-14)
    assert np.all(np.linalg.eigvalsh(c) > 0)
    np.testing.assert_allclose(domain.saddle_m,
                               ORIGIN + speaking_segment()[1]*[-1, -1, 1])


def test_compliance_convergence():
    body, history = adaptive_box(
        cells=6, limit=48, rates=(5000.,), tolerance=.12,
    )
    assert len(history) > 1
    assert history[-1][1] <= .12 < history[0][1]
    assert body.structure.grid.n == history[-1][0]+3
    with pytest.raises(ValueError, match="unresolved saddle"):
        adaptive_box(cells=6, limit=12, rates=(5000.,), tolerance=.01)


def test_power_and_reciprocity(domain):
    state = domain.initial()
    dt = 3e-6
    trial = domain.trial(state, dt)
    m = trial.mobility
    np.testing.assert_allclose(m, m.T, atol=1e-13)
    assert min(np.linalg.eigvalsh(m)) > 0.
    force = np.array([.2, -.8, 2.])
    step = trial.advance(force)
    assert step.bridge_work_j == pytest.approx(dt*force @ m @ force)
    assert 0 < step.loss_j < step.bridge_work_j
    assert 0 < step.air_step.work_j < step.bridge_work_j
    assert abs(step.residual_j) < 1e-7*step.bridge_work_j
    trace = domain.trace @ trial.response
    offset, reaction = domain.air.reaction(state.air, dt, trace)
    expected = offset + reaction @ force
    np.testing.assert_allclose(trace.T @ step.air_step.force_n,
                               expected, atol=1e-16)
    assert not state.air.field.any()
    assert not state.q.any()


def test_aperture_and_pressure_feedback(domain):
    start = domain.initial()
    z = start.air.axes[2]
    box = geometry()
    bottom = np.argmin(abs(z-BACK))
    top = np.argmin(abs(z-BACK-box.depth))
    data = start.air.field.copy()
    back = next(t for t in domain.air.traces if (t.axis, t.side) == (2, 1))
    inside = back.tag[bottom] >= 0
    data[:, :, 2*bottom:2*top, 0] = inside[:, :, None]
    wet = domain.initial(lambda *args: data)
    dt = 2e-6
    air = domain.air
    result = air.step(wet.air, dt, np.zeros(air.size))
    outside = result.state.field[:, :, 2*top, 0]
    x, y = start.air.axes[:2]
    xx = (x[1:]+x[:-1])/2 - ORIGIN[0]
    yy = (y[1:]+y[:-1])/2 + box.center[1]
    hole = np.hypot(xx[:, None], yy) < box.radius
    cells = outside.reshape(len(xx), 2, len(yy), 2).mean(axis=(1, 3))
    assert np.min(cells[hole]) > 0
    assert np.min(abs(cells)) == 0
    trial = domain.trial(wet, dt)
    assert np.linalg.norm(trial.velocity_m_s) > 0
    step = trial.advance(np.zeros(3))
    assert step.air_step.work_j < 0
    assert abs(step.residual_j) < 1e-12


def test_relative_velocity_and_mesh_work(domain):
    start = domain.initial()
    axes = [a.copy() for a in start.air.axes]
    dt = .5e-6
    axes[2][1:-1] += .015*dt
    trial = domain.trial(start, dt, axes)
    step = trial.advance([0., 0., 1.])
    air = step.air_step
    speed = domain.trace @ ((step.state.v + start.v)/2)
    assert air.motion_j > 0
    assert air.work_j-air.motion_j == pytest.approx(
        -dt*(speed @ air.force_n), abs=1e-19,
    )
    assert abs(step.residual_j-air.residual_j) < 1e-10*step.bridge_work_j
    assert abs(step.residual_j) < 1e-7*(step.bridge_work_j+air.motion_j)
    assert not step.state.air.axes[2].flags.writeable
