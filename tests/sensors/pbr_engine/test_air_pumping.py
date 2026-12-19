"""Vented pocket dynamics, direct-air funding and replay."""

from dataclasses import replace
from math import pi

import numpy as np
import pytest
from scipy.linalg import expm

from sensetwin.sensors.audio.pbr_engine.physics.air_pumping import (
    Air, Gap, Groove, increment,
)
from sensetwin.sensors.audio.pbr_engine.physics.prefix_balance import (
    Contact, Infeasible, Modal, State, Trial, Work,
)
from sensetwin.sensors.audio.pbr_engine.render.air_pumping import (
    Pump, Scene, replay, step,
)
from test_prefix_balance import A, EMPTY, LEFT, bind, point

DT = 1e-6
V = 1e-6
END = V - 1e-10
G = Groove(.005, 1e-6, .001, 1e7)
GAP = Gap(1.2, 340., V, G)
REST = Air(V, 0., 0., 0.)
PUMP = Pump("vent", A, "normal", "fixture stroke", GAP, REST)
SCENE = Scene(EMPTY, (PUMP,))
TRIAL = Trial(0, DT, (), ((A, Contact(0.)),))
BOUND = bind([point(normal=-1e-8)], dt=DT)


def balance(x):
    out = x.closing_j + x.loss_j + x.radiated_j
    assert out == pytest.approx(x.opening_j + x.work_j, rel=1e-12, abs=0.)


def test_seal_and_silence():
    quiet = increment(GAP, REST, V, DT)
    assert quiet.closing == REST
    assert quiet.radiated_j == quiet.loss_j == quiet.work_j == 0.
    closed = increment(replace(GAP, groove=None), REST, END, DT)
    assert closed.radiated_j == closed.loss_j == closed.flow_m3_s == 0.
    assert closed.closing.pressure_pa == pytest.approx(13.872)
    balance(closed)


def test_discharge_and_parity():
    binding = bind([point(normal=-1e-8)], [], dt=DT)
    detached = Trial(1, 2 * DT, (), ())
    records = ((binding, TRIAL, (END,)), (binding, detached, (END,)))
    first = step(SCENE, *records[0])
    last = step(first.scene, *records[1])
    assert tuple(replay(SCENE, records)) == (first, last)
    x, y = first.pulses[0], last.pulses[0]
    balance(x)
    balance(y)
    assert x.flow_m3_s > 0 and x.loss_j > 0
    assert y.work_j == 0 and y.radiated_j > 0
    assert y.closing_j < y.opening_j == x.closing_j
    assert first.trial.contacts[0][1].direct_air_j == Work(x.work_j, 0.)


def test_spherical_flux_matches_radiation():
    x = increment(GAP, REST, END, DT)
    t, p = PUMP.arrival(x, 1., DT)
    assert t == pytest.approx(DT + .999 / 340)
    assert p > 0
    assert 4 * pi * p**2 * DT / (1.2 * 340) == pytest.approx(
        x.radiated_j, rel=1e-12, abs=0.)


def test_no_double_spend():
    full = Modal(1e-8, 0., 0., ((A, Work(1e-8, 0.)),))
    trial = replace(TRIAL, banks=((LEFT, full),))
    scene = Scene(State(0., ((LEFT, 0.),)), (PUMP,))
    with pytest.raises(Infeasible, match="joint"):
        step(scene, BOUND, trial, (END,))
    assert step(scene, BOUND, trial, (V,)).pulses[0].closing == REST
    claim = Contact(0., Work(1e-10, 0.))
    with pytest.raises(ValueError, match="allocated"):
        step(SCENE, BOUND, replace(TRIAL, contacts=((A, claim),)), (END,))


def test_multiple_openings_share_one_mechanism():
    pump = replace(PUMP, mechanism="friction")
    scene = Scene(EMPTY, (pump, replace(pump, opening_id="other")))
    with pytest.raises(Infeasible, match="friction"):
        step(scene, BOUND, TRIAL, (END, END))
    binding = bind([point(slide=-1e-8)], dt=DT)
    result = step(scene, binding, TRIAL, (END, END))
    debit = result.trial.contacts[0][1].direct_air_j
    assert debit == Work(0., 2 * result.pulses[0].work_j)


def test_missing_evidence():
    with pytest.raises(ValueError):
        replace(PUMP, evidence="")
    with pytest.raises(ValueError):
        replace(G, resistance_pa_s_m3=-1.)
    with pytest.raises(ValueError):
        Scene(EMPTY, (PUMP, PUMP))
    with pytest.raises(ValueError):
        step(SCENE, BOUND, TRIAL, ())
    with pytest.raises(ValueError):
        step(SCENE, bind([], dt=DT), replace(TRIAL, contacts=()), (END,))


def _error(n):
    # Continuous linear system for free relaxation, independent SI values.
    c = V / (1.2 * 340**2)
    l = 1.2 * .005 / 1e-6
    m = 1.2 / (4 * pi * .001)
    r = 340 * m / .001
    matrix = np.array([
        [0., -1 / c, 0.],
        [1 / l, -(1e7 + r) / l, r / l],
        [0., r / m, -r / m],
    ])
    duration = 1e-5
    exact = expm(duration * matrix) @ [10., 0., 0.]
    air = Air(V, 10., 0., 0.)
    for _ in range(n):
        x = increment(GAP, air, V, duration / n)
        balance(x)
        air = x.closing
    result = [air.pressure_pa, air.flow_m3_s, air.reactive_m3_s]
    return np.linalg.norm(result / exact - 1)


def test_second_order_convergence():
    coarse, fine = _error(16), _error(32)
    assert 3.9 < coarse / fine < 4.1
    assert fine < 1e-4
