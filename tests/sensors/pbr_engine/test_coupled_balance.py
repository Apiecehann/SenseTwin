"""Analytic counterexamples for verified simultaneous contact work."""

from dataclasses import replace

import pytest

from sensetwin.sensors.audio.pbr_engine.core.point_binding import CoupledSolve
from sensetwin.sensors.audio.pbr_engine.physics.admissible_solve import solve
from sensetwin.sensors.audio.pbr_engine.physics.prefix_balance import (
    Contact, Infeasible, Modal, State, Work, advance,
)
from test_admissible_solve import MODEL, OPEN, balance, evidence
from test_prefix_balance import (
    A, B, EMPTY, LEFT, RIGHT, ROW, bind, point, trial,
)


def verified(data, key=A):
    step, *rest = data.clock
    points = tuple(p for p in step.points if p.interaction == key)
    record = CoupledSolve(0, 0, 0, 0., 1., key, points, "solve-42")
    first = replace(step, coupled_solves=(*step.coupled_solves, record))
    return replace(data, clock=(first, *rest))


def test_return_is_debited_without_imposing_a_normal_drive():
    item = point(normal=5.998e-6, slide=-11.242e-6)
    raw = bind([item])
    with pytest.raises(Infeasible, match="normal"):
        advance(EMPTY, raw, trial())
    data = verified(raw)
    with pytest.raises(Infeasible, match="joint"):
        advance(EMPTY, data, trial(texture=5.245e-6))
    with pytest.raises(Infeasible, match="normal"):
        advance(EMPTY, data, trial(impact=1e-25))
    accepted = advance(EMPTY, data, trial(texture=5.244e-6))
    assert accepted.time_s == 1.
    assert data.clock[0].points == (item,)
    assert EMPTY.time_s == 0.


def test_positive_friction_even_below_normal_roundoff():
    item = point(normal=-1., slide=2.856e-19)
    data = verified(bind([item]))
    assert advance(EMPTY, data, trial(impact=.5)).time_s == 1.
    with pytest.raises(Infeasible, match="friction"):
        advance(EMPTY, data, trial(texture=1e-30))
    state = State(0., ((LEFT, 0.),))
    source = ((A, Work(.25, 1e-30)),)
    bank = Modal(.25, 0., 0., source)
    with pytest.raises(Infeasible, match="friction"):
        advance(state, data, trial(banks=((LEFT, bank),)))


def test_exact_cancellation_leaves_no_spendable_roundoff():
    data = verified(bind([point(normal=1., slide=-1.)]))
    with pytest.raises(Infeasible, match="joint"):
        advance(EMPTY, data, trial(texture=1e-30))


def test_mechanical_exchange_and_storage_are_counted_once():
    data = verified(bind([point(normal=.75, slide=-1.)]))
    state = State(0., ((LEFT, .25),), ((A, .25),))
    bank = Modal(0., 0., 0., ((A, Work(-.25, 0.)),))
    banks = ((LEFT, bank),)
    with pytest.raises(Infeasible, match="joint"):
        advance(state, data, trial(texture=.76, banks=banks))
    result = advance(state, data, trial(texture=.75, banks=banks))
    assert result == State(1., ((LEFT, 0.),))


def test_exchange_inside_one_interaction():
    data = verified(bind([point(normal=.5, slide=-1.)]))
    source = ((A, Work(-.5, .5)),)
    state = State(0., ((LEFT, 0.),))
    banks = ((LEFT, Modal(0., 0., 0., source)),)
    assert advance(state, data, trial(banks=banks)).time_s == 1.


def test_modal_return_cannot_create_positive_friction_output():
    data = verified(bind([point(normal=-1., slide=.1)]))
    state = State(0., ((LEFT, .5), (RIGHT, 0.)))
    back = Modal(0., 0., 0., ((A, Work(0., -.5)),))
    out = Modal(.25, 0., 0., ((A, Work(0., .25)),))
    with pytest.raises(Infeasible, match="friction"):
        advance(state, data, trial(banks=((LEFT, back), (RIGHT, out))))


def test_one_opening_cannot_fund_two_unrelated_withdrawals():
    other = (0, (5, 6))
    data = bind([point(), point(1, B), point(2, other, normal=-1.)])
    data = verified(verified(data), B)
    state = State(0., ((LEFT, .5),))
    sources = ((A, Work(-.5, 0.)), (B, Work(-.5, 0.)),
               (other, Work(.5, 0.)))
    bank = Modal(0., 0., 0., sources)
    contacts = tuple((key, Contact(0.)) for key, _ in sources)
    claim = replace(trial(banks=((LEFT, bank),)), contacts=contacts)
    with pytest.raises(Infeasible, match="withdrawals"):
        advance(state, data, claim)


def test_only_normal_ownership_excludes_unclaimed_loss():
    item = replace(point(normal=-1., slide=-2., roll=.25),
                   owner=None, status="normal_only")
    data = verified(bind([item]))
    assert advance(EMPTY, data, trial(impact=.75)).time_s == 1.
    with pytest.raises(Infeasible, match="joint"):
        advance(EMPTY, data, trial(impact=.751))
    with pytest.raises(Infeasible, match="friction"):
        advance(EMPTY, data, trial(texture=.1))


def test_no_other_step_or_pair_can_reuse_attestation():
    item = point(normal=-1., slide=.25)
    data = verified(bind([item], [item]))
    state = advance(EMPTY, data, trial())
    with pytest.raises(Infeasible, match="friction"):
        advance(state, data, trial(1))
    data = verified(bind([item, point(1, B, normal=.1)]))
    contacts = ((A, Contact(0.)), (B, Contact(0.)))
    with pytest.raises(Infeasible, match="joint"):
        advance(EMPTY, data, replace(trial(), contacts=contacts))


@pytest.mark.parametrize("change", [
    dict(capture_sequence=1), dict(sample_index=1), dict(substep_index=1),
    dict(start_s=.1), dict(end_s=.5), dict(interaction=B), dict(points=()),
    dict(solve_id=" "), dict(points=(point(normal=-1.),)),
])
def test_reject_invalid_provenance(change):
    data = verified(bind([point(normal=-1., slide=.1)]))
    first, = data.clock
    wrong = replace(first.coupled_solves[0], **change)
    step = replace(first, coupled_solves=(wrong,))
    with pytest.raises(ValueError, match="coupled"):
        advance(EMPTY, replace(data, clock=(step,)), trial())


def test_no_ambiguous_owner_or_duplicate_coverage():
    other = replace(point(1), owner=replace(ROW, segment_id="other"))
    with pytest.raises(ValueError, match="owners"):
        advance(EMPTY, verified(bind([point(), other])), trial())
    data = verified(bind([point()]))
    with pytest.raises(ValueError, match="duplicate"):
        advance(EMPTY, verified(data), trial())


def test_piecewise_retry_preserves_original_wrench():
    data = verified(evidence(.25, -1.))

    def evaluate(history):
        x = history[0][0, 1] - .5
        return balance(Work(0., (x - .21) * (x - .27)))

    result = solve(OPEN, data, 0, MODEL, evaluate)
    assert .21 <= result.fraction <= .27
    assert OPEN.time_s == 0.
