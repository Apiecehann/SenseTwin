"""Per-pair causal unloading and current-only excitation checks."""

from dataclasses import replace

import pytest

from sensetwin.sensors.audio.pbr_engine.physics.admissible_solve import solve
from sensetwin.sensors.audio.pbr_engine.physics.prefix_balance import (
    Contact, Infeasible, Modal, State, Trial, Work, advance, assess,
)
from sensetwin.sensors.audio.pbr_engine.render.native_batch import NativeBatch
from sensetwin.sensors.audio.pbr_engine.render.point_trial import fixed_step
from test_admissible_solve import MODEL, balance
from test_native_parity import native_lib
from test_point_trial import _bind, _data, _row, scene
from sensetwin.sensors.audio.pbr_engine.core.point_binding import CoupledSolve
from test_geometry_tolerance import UP, attach, candidate, capture
from test_prefix_balance import A, B, EMPTY, LEFT, bind, trial


def step(i, normal, slide=0., pair=A, force=-1.):
    data = capture(UP, (1., 0., force), (slide, 0., -normal), (pair,))
    first, = data.clock
    record, = first.coupled_solves
    pt, = first.points
    points = (replace(pt, owner=replace(pt.owner, world=pair[0])),)
    record = replace(record, points=points)
    clock = dict(start_s=float(i), end_s=i + 1.)
    current = replace(first, points=points, **clock,
                      coupled_solves=(replace(record, **clock),))
    return replace(data, clock=(current,))


def at(state, normal, **kwargs):
    data = step(state.time_s, normal, **kwargs)
    banks = tuple((k, Modal(e, 0., 0.)) for k, e in state.banks)
    claim = replace(trial(banks=banks), end_s=state.time_s + 1.)
    return advance(state, data, claim)


def test_unloading_prefix_and_retry():
    prior = at(EMPTY, -4.)
    assert prior.unallocated == ((A, 4.),)
    with pytest.raises(Infeasible, match="joint"):
        at(prior, 5.)
    last = at(prior, 3.)
    assert last.unallocated == ((A, 1.),)
    with pytest.raises(Infeasible):
        at(last, 2.)
    with pytest.raises(Infeasible):
        at(EMPTY, 1.)
    assert at(last, 1.).unallocated == ((A, 0.),)


def test_missing_force_gap_and_recontact():
    prior = at(EMPTY, -1.)
    unloaded = at(prior, 0., force=0.)
    assert not unloaded.unallocated
    gap = advance(prior, bind([], []), Trial(1, 2., (), ()))
    assert gap == unloaded
    with pytest.raises(Infeasible):
        at(gap, .5)
    with pytest.raises(ValueError, match="duplicate"):
        at(replace(prior, unallocated=prior.unallocated * 2), 0.)


@pytest.mark.parametrize("other", [B, (1, A[1])])
def test_no_transfer(other):
    prior = at(EMPTY, -1.)
    data = step(1, .25, pair=other)
    claim = Trial(0, 2., (), ((other, Contact(0.)),))
    with pytest.raises(Infeasible, match="joint"):
        advance(prior, data, claim)


def test_air_and_storage_cannot_spend_unallocated_work():
    prior = at(EMPTY, -1.)
    data = step(1, .75, -.5)
    with pytest.raises(Infeasible, match="current joint"):
        advance(prior, data, replace(trial(texture=.25), end_s=2.))
    with pytest.raises(Infeasible, match="joint"):
        advance(prior, data, replace(trial(stored=.1), end_s=2.))
    assert at(prior, .75, slide=-.5).unallocated == ((A, .75),)


def test_signed_bank_release_and_quiet_decay():
    prior = at(State(0., ((LEFT, 1.),)), -.5)
    returned = Modal(.5, .125, .125, ((A, Work(-.25, 0.)),))
    proposal = replace(trial(banks=((LEFT, returned),)), end_s=2.)
    data = step(1, .5)
    accepted = advance(prior, data, proposal)
    assert accepted.unallocated == ((A, .25),)
    decay = Modal(.25, .125, .125)
    quiet = Trial(2, 3., ((LEFT, decay),), ())
    assert advance(accepted, bind([], [], []), quiet) == State(
        3., ((LEFT, .25),))


def test_no_tolerance_or_rounding_credit():
    data = attach(capture())
    opening = State(0., ((LEFT, 0.),))
    state, checks = assess(opening, data, candidate(4.e-13))
    assert checks[A, "friction"][1] > 0.
    assert dict(state.unallocated)[A] <= -checks[A, "joint"][0]
    prior = advance(EMPTY, step(0, -1.), trial(impact=1.e-30))
    with pytest.raises(Infeasible):
        at(prior, 1.)


def test_candidate_search_must_replay_without_extra_drive():
    prior = at(State(0., ((LEFT, 1.),)), -1.)
    data = step(1, .5, -.125)

    def evaluate(loads):
        x = loads[0][0, 1] - .5
        return balance(Work(0., (x - .21) * (x - .27)))

    result = solve(prior, data, 0, MODEL, evaluate)
    assert .21 <= result.fraction <= .27
    assert prior.unallocated == ((A, 1.),)


def _continuous_binding():
    data = _data()
    data["point_count"][:] = 1
    data["shape1"][:] = 1
    data["force_on_body0_world_n"][:] = [0., 0., -1.]
    for key in ("relative_velocity_m_s", "post_relative_velocity_m_s"):
        data[key][1] = [0., 0., -.1]
    row = replace(_row(), shape_pairs=((0, 1),),
                  end_s=data["substep_time_s"][-1])
    binding = _bind(data, (row,))
    steps = []
    for t in binding.clock:
        key = t.points[0].interaction
        claim = CoupledSolve(5, 24, t.substep_index, t.start_s, t.end_s,
                             key, t.points, "verified")
        steps.append(replace(t, coupled_solves=(claim,)))
    return replace(binding, clock=tuple(steps))


def test_fixed_response_origin_and_split(native_lib, scene):
    binding = _continuous_binding()
    batch = NativeBatch(native_lib)
    args = (binding.original_rows, {0: scene})
    first = fixed_step(batch, binding, 0, *args, previous=None)
    last = fixed_step(batch, binding, 1, *args, previous=first)
    assert last.state.unallocated < first.state.unallocated
    assert last.residuals(binding)
    assert advance(last.opening, binding, last.trial) == last.state
    with pytest.raises(Infeasible):
        advance(last.opening, binding, replace(last.trial))
