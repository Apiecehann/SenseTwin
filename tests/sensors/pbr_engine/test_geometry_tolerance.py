"""Stage two comparison with an independently attested support plane."""

from dataclasses import replace

import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.core.contact_work import impulse_work_j
from sensetwin.sensors.audio.pbr_engine.core.point_binding import Column, Face
from sensetwin.sensors.audio.pbr_engine.physics.admissible_solve import solve
from sensetwin.sensors.audio.pbr_engine.physics.pair_prefix import measured
from sensetwin.sensors.audio.pbr_engine.physics.prefix_balance import (
    Contact, Infeasible, Modal, State, Work, advance, assess,
)
from sensetwin.sensors.audio.pbr_engine.render.point_trial import _Fixed
from sensetwin.sensors.audio.pbr_engine.render.point_wrench import (
    Projection, face_change,
)
from test_admissible_solve import MODEL, OPEN, balance
from test_coupled_balance import verified
from test_prefix_balance import (
    A, B, LEFT, RIGHT, bind, driven, point, trial,
)

TILT = (4.e-6, 0., 1.)
UP = (0., 0., 1.)
FORCE = (-2.e-6, 0., -1.)
SPEED = (5.e-6, 0., 1.)


def capture(normal=TILT, force=FORCE, speed=SPEED, pairs=(A,)):
    n = len(pairs)
    zero = np.zeros((n, 3))
    rows = dict(
        normal_a_to_b=np.tile(normal, (n, 1)),
        force_on_body0_world_n=np.tile(force, (n, 1)),
        torque_on_body0_contact_nm=zero,
        relative_angular_velocity_rad_s=zero,
        post_relative_angular_velocity_rad_s=zero,
        relative_velocity_m_s=zero,
        post_relative_velocity_m_s=np.broadcast_to(speed, (n, 3)) * 2.,
        duration_s=np.ones(1), point_count=np.array([n]),
    )
    work = impulse_work_j(rows)
    points = [point(i, key, *work[i]) for i, key in enumerate(pairs)]
    data = bind(points)
    for key in set(pairs):
        data = verified(data, key)
    columns = tuple(Column(k, v.dtype.str, v.shape, v.tobytes())
                    for k, v in rows.items())
    return replace(data, columns=columns)


def attach(data, **changes):
    step, = data.clock
    record = next(c for c in step.coupled_solves if c.interaction == A)
    face = replace(Face(record, UP, 5.e-6), **changes)
    return replace(data, clock=(replace(step, faces=(face,)),))


def candidate(value):
    return trial(banks=((LEFT, driven(value)),))


def test_local_modal_residual():
    raw = capture()
    assert raw.clock[0].points[0].signed_work_j[1] > 0
    proposal = candidate(4.e-13)
    state = State(0., ((LEFT, 0.),))
    with pytest.raises(Infeasible, match="friction"):
        advance(state, raw, proposal)
    data = attach(raw)
    result, checks = assess(state, data, proposal)
    residual, limit = checks[A, "friction"]
    assert residual == 4.e-13
    assert limit == 2.e-6 * 5.e-6
    assert checks[A, "joint"][1] == 0.
    assert advance(state, data, proposal) == result
    assert result.banks == ((LEFT, residual),)
    with pytest.raises(Infeasible, match="tolerance"):
        advance(state, data, candidate(np.nextafter(limit, np.inf)))


def test_direct_air_joint_and_storage_stay_strict():
    data = attach(capture())
    state = State(0., ())
    with pytest.raises(Infeasible, match="friction"):
        advance(state, data, trial(texture=1.e-30))
    with pytest.raises(Infeasible, match="joint"):
        advance(state, data, trial(stored=2.))
    normal = -data.clock[0].points[0].signed_work_j[0]
    with pytest.raises(Infeasible, match="joint"):
        advance(state, data, trial(stored=normal))


def test_sum_of_positive_sources():
    data = attach(capture())
    state = State(0., ((LEFT, 0.), (RIGHT, 0.)))
    claim = driven(6.e-12)
    proposal = trial(banks=((LEFT, claim), (RIGHT, claim)))
    with pytest.raises(Infeasible, match="friction"):
        advance(state, data, proposal)


def test_no_cross_pair():
    data = attach(capture(pairs=(A, B)))
    modal = Modal(1.e-18, 0., 0., ((B, Work(0., 1.e-18)),))
    claims = ((A, Contact(0.)), (B, Contact(0.)))
    step = replace(trial(banks=((LEFT, modal),)), contacts=claims)
    with pytest.raises(Infeasible, match="friction"):
        advance(State(0., ((LEFT, 0.),)), data, step)


def test_opposing_changes_cancel_before_check():
    speeds = [SPEED, (-6.e-6, 0., 1.)]
    data = attach(capture(speed=speeds, pairs=(A, A)))
    _, checks = assess(State(0., ()), data, trial())
    assert checks[A, "friction"][1] == 0.


def test_no_reprojection_of_normal_only_load():
    raw = capture()
    step, = raw.clock
    item = replace(step.points[0], status="normal_only")
    step = replace(step, points=(item,), coupled_solves=())
    data = attach(verified(replace(raw, clock=(step,))))
    with pytest.raises(ValueError, match="unchanged full loads"):
        advance(State(0., ()), data, trial())


@pytest.mark.parametrize("change", [
    dict(max_chord=1.e-6), dict(max_chord=np.inf),
    dict(nominal_a_to_b=(0., 0., -1.)), dict(nominal_a_to_b=(0.,) * 3),
])
def test_unsupported(change):
    with pytest.raises(ValueError):
        advance(State(0., ()), attach(capture(), **change), trial())


def test_stale_and_duplicate():
    data = attach(capture())
    step, = data.clock
    face, = step.faces
    stale = replace(face, solve=replace(face.solve, substep_index=1))
    for faces in ((stale,), (face, face)):
        broken = replace(data, clock=(replace(step, faces=faces),))
        with pytest.raises(ValueError, match="face evidence"):
            advance(State(0., ()), broken, trial())


def test_axial_identical_and_opposite_change():
    axial = capture(force=tuple(-np.array(TILT)), speed=TILT)
    measured = capture(normal=UP)
    for data in (attach(axial), attach(measured),
                 attach(measured, nominal_a_to_b=TILT)):
        _, checks = assess(State(0., ()), data, trial())
        assert checks[A, "friction"][1] == 0.


def test_partial_and_air():
    data = attach(capture(speed=(3.e-6, 0., 1.)))
    state = State(0., ((LEFT, 0.),))
    proposal = candidate(5.e-12)
    _, checks = assess(state, data, proposal)
    excess, limit = checks[A, "friction"]
    assert 0 < excess < limit < 6.e-12
    assert advance(state, data, proposal).time_s == 1.
    with pytest.raises(Infeasible, match="air"):
        advance(State(0., ()), data, trial(texture=5.e-12))


def test_search_and_wrench():
    data = attach(capture())
    observed = []

    def measure(history):
        force = history[0]
        x = force[2, 1] + .75
        observed.append(force)
        return balance(Work(0., 5.e-12 + x*x * 1.e-8))

    result = solve(OPEN, data, 0, MODEL, measure)
    assert abs(result.fraction - .25) < .023
    envelope = ((1 - result.fraction) * np.array(MODEL.first)
                + result.fraction * np.array(MODEL.second))
    expected = np.outer((*FORCE, 0., 0., 0.), envelope)
    np.testing.assert_array_equal(observed[-1], expected)


def test_prescribed_slide_change_keeps_joint_charge():
    data = attach(capture(force=(0., 0., -1.), speed=(3.e-6, 0., 1.)))
    face, = data.clock[0].faces
    normal = np.array(TILT) / np.linalg.norm(TILT)
    pickup = np.array([[1., 0., 0.]])
    side = np.zeros(3), pickup, pickup
    projection = Projection(face.solve.points[0], np.zeros(3), normal,
                            np.eye(3), ((LEFT, side), (RIGHT, side)))
    loads = {0: np.array([[0., 0., -1., 1., 0., 0.]]).T}
    initial = {LEFT: [[0.]], RIGHT: [[0.]]}
    terminal = {LEFT: np.array([[2.e-6]]), RIGHT: np.array([[1.e-6]])}
    shift = face_change(face, {0: projection}, loads, initial, terminal)
    assert shift == pytest.approx(4.e-12, abs=1.e-22)
    origin = _Fixed(None, {}, (shift,))
    opening = State(0., ((LEFT, 0.),))
    claim = measured(candidate(6.e-12), origin, opening, data)
    result, checks = assess(opening, data, claim)
    excess, limit = checks[A, "friction"]
    assert 0. < excess < limit == shift
    assert advance(opening, data, claim) == result
    assert dict(result.unallocated)[A] <= -checks[A, "joint"][0]
    with pytest.raises(Infeasible, match="friction"):
        advance(opening, data, replace(claim))
    with pytest.raises(Infeasible, match="friction"):
        larger = measured(candidate(9.e-12), origin, opening, data)
        advance(opening, data, larger)
