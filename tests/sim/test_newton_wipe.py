"""Counterexamples for interpreting Wipe motion as solved work."""

from types import SimpleNamespace

import numpy as np
import pytest

from sensetwin.sim.backends.newton_wipe import Step, inspect_wipe


REST = np.array([
    [0., 0., .001],
    [.01, 0., .001],
    [0., .01, .001],
    [0., 0., .011],
])
MODEL = SimpleNamespace(
    shape_body=[-1],
    particle_radius=np.full(4, .0015),
    tet_indices=np.array([[0, 1, 2, 3]]),
)
DT = .001


def _contacts(count=2):
    return SimpleNamespace(
        soft_contact_count=[count],
        soft_contact_max=2,
        soft_contact_shape=[0, 0],
        soft_contact_particle=[0, 1],
        soft_contact_normal=[[0, 0, 1]] * 2,
        soft_contact_body_pos=[[0., 0., 0.], [.01, 0., 0.]],
        soft_contact_body_vel=np.zeros((2, 3)),
        force=np.zeros((2, 6)),
    )


def _trace(*steps):
    return inspect_wipe(MODEL, REST, 0, range(7, 9), DT, steps)


def test_quiet_then_pressed_geometry_cannot_fund_work():
    lifted = REST + [0., 0., .01]
    pressed = REST.copy()
    pressed[3, 2] -= .002
    trace = _trace(
        Step(7, DT, lifted, REST, _contacts(0)),
        Step(8, DT, REST, pressed, _contacts()),
    )
    assert trace.frames[0] == ()
    row = trace.frames[1][0]
    assert row.clearance_m == pytest.approx(-.0005)
    assert dict(row.edge_changes)[3] == pytest.approx(-.2)
    assert row.delta_xy_m == (0., 0.)
    with pytest.raises(ValueError, match="traction"):
        trace.require_patch_work()


def _stroke(dx):
    middle = REST.copy()
    middle[:2, 0] += [dx, -dx]
    second = _contacts()
    second.soft_contact_body_pos[0][0] += dx
    second.soft_contact_body_pos[1][0] -= dx
    return _trace(
        Step(7, DT, REST, middle, _contacts()),
        Step(8, DT, middle, REST, second),
    )


def test_stick_and_reversing_slide_have_identical_net_motion():
    stick = _stroke(0.)
    slide = _stroke(.001)
    moves = np.array([[r.delta_xy_m for r in f] for f in slide.frames])
    np.testing.assert_allclose(moves.sum(axis=0), 0.)
    np.testing.assert_allclose(moves[:, :, 0],
                               [[.001, -.001], [-.001, .001]])
    assert all(r.delta_xy_m == (0., 0.) for f in stick.frames for r in f)
    # Two possible load distributions with the same net force.
    opposing = np.array([[-1., 0.], [1., 0.]])
    np.testing.assert_equal(opposing.sum(axis=0), np.zeros(2))
    assert np.sum(opposing * moves[0]) == pytest.approx(-.002)
    with pytest.raises(ValueError, match="traction"):
        slide.require_patch_work()


@pytest.mark.parametrize("tick,dt", [(7, DT), (9, DT), (8, DT * 2)])
def test_reject_bad_clock(tick, dt):
    with pytest.raises(ValueError, match="clock"):
        _trace(Step(7, DT, REST, REST, _contacts(0)),
               Step(tick, dt, REST, REST, _contacts()))


def test_reject_incomplete_interval():
    with pytest.raises(ValueError):
        _trace(Step(7, DT, REST, REST, _contacts()))


def test_reject_overflow_before_reading_rows():
    with pytest.raises(ValueError, match="overflow"):
        _trace(Step(7, DT, REST, REST, _contacts(3)),
               Step(8, DT, REST, REST, _contacts()))


def test_public_solver_contact_force_update_unavailable():
    from newton import solvers

    proxy = solvers.experimental.coupled.SolverCoupledProxy
    for solver in (proxy, solvers.SolverVBD):
        assert solver.update_contacts is solvers.SolverBase.update_contacts
        with pytest.raises(NotImplementedError):
            solver.update_contacts(object.__new__(solver), _contacts())


def test_same_surface_stroke_does_not_fix_sealed_pressure():
    # Two blind recesses under the same footprint differ only in depth.
    # Compliance is proportional to initial volume for the same gas.
    footprint = .001
    stroke = .0001 * footprint
    volumes = np.array([.001, .002]) * footprint
    np.testing.assert_allclose(stroke / volumes, [.1, .05])
    moved = REST - [0., 0., .0001]
    trace = _trace(Step(7, DT, REST, moved, _contacts()),
                   Step(8, DT, moved, moved, _contacts()))
    with pytest.raises(ValueError, match="seal"):
        trace.require_sealed_gap()
