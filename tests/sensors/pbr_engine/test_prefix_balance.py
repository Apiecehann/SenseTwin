"""Fixed-drive contact and modal balance at completed physical steps."""
from dataclasses import replace

import pytest

from sensetwin.sensors.audio.pbr_engine.core.point_binding import (
    Binding, BoundPoint, Lifecycle, Step,
)
from sensetwin.sensors.audio.pbr_engine.physics.prefix_balance import (
    Contact, Infeasible, Modal, State, Trial, Work, advance,
)
from test_shared_work import DRIVE, SR, _run, measure

A = (0, (2, 3))
B = (0, (3, 4))
LEFT = (0, "body")
RIGHT = (0, "bench")
ROBOT = (0, "robot")
EMPTY = State(0., ())
ROW = Lifecycle(0, "pair", "segment", 0., 2., True, 1.)


def point(i=0, pair=A, normal=0., slide=0., roll=0., spin=0.):
    return BoundPoint(i, pair[0], pair[1], pair[1],
                      (normal, slide, roll, spin), ROW, "active")


def bind(*groups, dt=1.):
    steps = tuple(Step(i, i * dt, (i + 1) * dt, tuple(group))
                  for i, group in enumerate(groups))
    return Binding(0, 0, (), steps, (ROW,))


def trial(index=0, stored=0., impact=0., texture=0., banks=()):
    claim = Contact(stored, Work(impact, texture))
    return Trial(index, index + 1., banks, ((A, claim),))


def driven(amount):
    return Modal(amount, 0., 0., ((A, Work(0., amount)),))


def test_joint_budget_and_retry():
    evidence = bind([point(slide=-1.)])
    keys = (LEFT, RIGHT, ROBOT)
    state = State(0., tuple((key, 0.) for key in keys))
    banks = tuple((key, driven(.25)) for key in keys)
    with pytest.raises(Infeasible, match="joint"):
        advance(state, evidence, trial(texture=.5, banks=banks))
    accepted = advance(state, evidence, trial(texture=.25, banks=banks))
    assert accepted.banks == tuple((key, .25) for key in keys)
    assert state.time_s == 0.
    with pytest.raises(ValueError, match="clock"):
        advance(accepted, evidence, trial(banks=banks))


def test_storage_impact_and_return():
    evidence = bind([point(normal=-3.)], [point(normal=2.)])
    with pytest.raises(Infeasible):
        advance(EMPTY, evidence, trial(stored=3., impact=1.))
    state = advance(EMPTY, evidence, trial(stored=2., impact=1.))
    assert state.compression == ((A, 2.),)
    assert advance(state, evidence, trial(1)) == State(2., ())
    with pytest.raises(Infeasible):
        advance(State(1., ()), evidence, trial(1))


def test_gap_cannot_transfer_storage():
    evidence = bind([], [point(normal=1.)])
    state = State(0., (), ((A, 1.),))
    with pytest.raises(ValueError, match="separation"):
        advance(state, evidence, Trial(0, 1., (), ()))


def test_no_future_or_unused_work():
    evidence = bind([point()], [point(slide=-2.)], [point()])
    with pytest.raises(Infeasible):
        advance(EMPTY, evidence, trial(texture=1.))
    with pytest.raises(ValueError, match="clock"):
        advance(EMPTY, evidence, trial(1))
    state = advance(EMPTY, evidence, trial())
    state = advance(state, evidence, trial(1))
    with pytest.raises(Infeasible):
        advance(state, evidence, trial(2, texture=1.))


def test_uncoupled_channels():
    with pytest.raises(Infeasible, match="friction"):
        advance(EMPTY, bind([point(normal=-1.)]), trial(texture=1.))
    with pytest.raises(Infeasible, match="normal"):
        advance(EMPTY, bind([point(roll=-1.)]), trial(impact=1.))


def test_swapped_and_signed_rolling_without_slip():
    swapped = replace(point(1, spin=.25), shapes=(3, 2), bodies=(3, 2))
    evidence = bind([point(roll=-1.), swapped])
    assert advance(EMPTY, evidence, trial(texture=.75)).time_s == 1.
    with pytest.raises(Infeasible):
        advance(EMPTY, evidence, trial(texture=1.))


def test_no_cross_subsidy_on_shared_bank():
    evidence = bind([point(slide=-1.), point(1, B, slide=-2.)])
    sources = ((A, Work(0., 2.)), (B, Work(0., 1.)))
    bank = Modal(2., .75, .25, sources)
    contacts = ((A, Contact(0.)), (B, Contact(0.)))
    proposal = Trial(0, 1., ((RIGHT, bank),), contacts)
    initial = State(0., ((RIGHT, 0.),))
    with pytest.raises(Infeasible, match="joint"):
        advance(initial, evidence, proposal)
    corrected = bind([point(slide=-2.), point(1, B, slide=-1.)])
    assert advance(initial, corrected, proposal).banks == ((RIGHT, 2.),)


def test_negative_source_and_silent_decay():
    state = State(0., ((LEFT, 2.),))
    evidence = bind([point(slide=.5)], [])
    source = ((A, Work(0., -.5)),)
    returned = Modal(1., .25, .25, source)
    state = advance(state, evidence, trial(banks=((LEFT, returned),)))
    decay = Modal(.5, .125, .375)
    silence = Trial(1, 2., ((LEFT, decay),), ())
    assert advance(state, evidence, silence).banks == ((LEFT, .5),)
    with pytest.raises(ValueError, match="coverage"):
        advance(state, evidence, replace(silence, banks=()))
    with pytest.raises(ValueError, match="unbound"):
        advance(state, evidence, replace(silence, banks=((LEFT, returned),)))


def test_reject_false_credit():
    fake = Modal(0., 0., 0., ((A, Work(0., -1.)),))
    with pytest.raises(ValueError, match="unbalanced"):
        advance(State(0., ((LEFT, 0.),)), bind([point(slide=1.)]),
                trial(banks=((LEFT, fake),)))


@pytest.mark.parametrize("bad", [-1., float("inf"), float("nan")])
def test_invalid_energy(bad):
    with pytest.raises(ValueError):
        advance(EMPTY, bind([point()]), trial(texture=bad))
    with pytest.raises(ValueError):
        advance(State(0., ((LEFT, 0.),)), bind([point()]),
                trial(banks=((LEFT, Modal(0., bad, 0.)),)))


def test_double_claims():
    evidence = bind([point()])
    with pytest.raises(ValueError, match="duplicate"):
        duplicate = replace(trial(), contacts=trial().contacts * 2)
        advance(EMPTY, evidence, duplicate)
    with pytest.raises(ValueError, match="duplicate"):
        advance(EMPTY, bind([point(), point()]), trial())
    duplicate = replace(driven(0.), sources=driven(0.).sources * 2)
    with pytest.raises(ValueError, match="duplicate"):
        advance(State(0., ((LEFT, 0.),)), evidence,
                trial(banks=((LEFT, duplicate),)))


def test_context_and_ignored_are_unavailable():
    owner = replace(ROW, power_w=0.)
    zero = replace(point(), status="zero_power", owner=owner)
    context = replace(point(1, slide=-1.), status="context")
    ignored = replace(point(2, slide=-1.), status="ignored", owner=None)
    evidence = bind([zero, context, ignored])
    with pytest.raises(Infeasible):
        advance(EMPTY, evidence, trial(texture=1.))


def test_normal_only_keeps_debits_without_unclaimed_credit():
    item = replace(point(normal=-1., slide=-2.), owner=None,
                   status="normal_only")
    assert advance(EMPTY, bind([item]), trial(impact=1.)) == State(1., ())
    with pytest.raises(Infeasible):
        advance(EMPTY, bind([item]), trial(texture=.1))
    debit = replace(item, signed_work_j=(-1., -2., .5, 0.))
    with pytest.raises(Infeasible, match="friction"):
        advance(EMPTY, bind([debit]), trial())


def test_shared_native_output(measure):
    rows, _ = _run(measure, [DRIVE, -.5 * DRIVE])
    stored, _, radiation, loss, _, a, b = rows[:, -1]
    assert a > 0 > b
    sources = ((A, Work(0., a)), (B, Work(0., b)))
    bank = Modal(stored, radiation, loss, sources)
    contacts = ((A, Contact(0.)), (B, Contact(0.)))
    duration = DRIVE.shape[1] / SR
    proposal = Trial(0, duration, ((RIGHT, bank),), contacts)
    state = State(0., ((RIGHT, 0.),))
    points = [point(slide=-a), point(1, B, slide=-b)]
    result = advance(state, bind(points, dt=duration), proposal)
    assert result.banks == ((RIGHT, stored),)
