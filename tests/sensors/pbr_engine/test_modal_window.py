"""Causal reference pressure with arbitrary observation deadlines."""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from sensetwin.sensors.audio.pbr_engine.core.constants import SR
from sensetwin.sensors.audio.pbr_engine.physics.bank import ModalBank
from sensetwin.sensors.audio.pbr_engine.physics.linear_response import (
    ModalResponse,
)
from sensetwin.sensors.audio.pbr_engine.render import modal_window
from sensetwin.sensors.audio.pbr_engine.render.modal_window import ModalWindow


@pytest.fixture
def bank():
    return ModalBank(
        frequency_hz=np.array([440., 72., 61.]),
        rt60_s=np.array([1000., np.log(1000)/(144*np.pi), 0.001]),
        mass_kg=np.array([1., 3., 2.]),
        radiation_gain=np.array([1.+2.j, 0.5j, -1.]),
        per_event_pickup_gains=np.array([[1., 1., 1.], [-1., 0., 1.]]),
        labels=("a", "b", "c"),
        loss_eta=np.ones(3),
    )


CHANGES = (
    (0., [2., -1.]),
    (4.25/SR, None),
    (6./SR, [-3., 4.]),
    (6.125/SR, [3., 0.]),
    (17./SR, None),
)


def _step(model, state, force, changes, time):
    while changes and changes[0][0] <= time:
        when, load = changes.pop(0)
        state = model.at(state, when, force).state
        force = load
    return model.at(state, time, force), force


@pytest.mark.parametrize("delay", [0., 5., 5.75])
def test_step_reference(bank, delay):
    receiver = ModalWindow(bank, delay_samples=delay)
    result = receiver.observe(0, 128, CHANGES)
    model = ModalResponse(bank)
    state, force = model.rest(), None
    changes = list(CHANGES)
    expected = np.zeros(len(result))
    for i in range(int(np.ceil(delay)), len(result)):
        time = (i-delay)/SR
        sample, force = _step(model, state, force, changes, time)
        expected[i], state = sample.pressure_pa, sample.state
    assert_allclose(result, expected, rtol=1.e-11, atol=1.e-16)
    final = model.at(state, len(result)/SR, force)
    actual = receiver.checkpoint().state
    assert_allclose(actual.q, final.state.q, atol=1.e-17)
    assert_allclose(actual.v, final.state.v, atol=1.e-16)


@pytest.mark.parametrize("delay", [0., 1.e-17, 11., 11.75, 150.5])
def test_arbitrary_splits_and_restore(bank, delay):
    receiver = ModalWindow(bank, delay_samples=delay)
    initial = receiver.checkpoint()
    expected = receiver.observe(0, 128, CHANGES)
    final = receiver.checkpoint()
    receiver.restore(initial)
    pieces = []
    edges = [0, 1, 4, 6, 7, 12, 17, 18, 76, 128]
    for start, stop in zip(edges, edges[1:]):
        changes = _prefix(start, stop)
        pieces.append(receiver.observe(start, stop, changes))
    assert_array_equal(np.concatenate(pieces), expected)
    actual = receiver.checkpoint()
    assert_array_equal(actual.pending_pa, final.pending_pa)
    assert_array_equal(actual.state.v, final.state.v)
    assert actual.changes == len(CHANGES)


def _prefix(start, stop):
    return [c for c in CHANGES if start/SR <= c[0] < stop/SR]


def test_gap_and_long_tail(bank, monkeypatch):
    receiver = ModalWindow(bank, delay_samples=10.5)
    baseline = receiver.observe(0, 5*SR+32, CHANGES)
    receiver = ModalWindow(bank, delay_samples=10.5)
    original = modal_window.numeric
    sizes = []

    def record(op, params, inputs, size):
        sizes.append(size)
        return original(op, params, inputs, size)

    monkeypatch.setattr(modal_window, "numeric", record)
    assert_array_equal(receiver.observe(0, 1, CHANGES[:1]), [0.])
    tail = receiver.observe(5*SR, 5*SR+32, CHANGES[1:])
    assert sum(sizes) == 1 + 32 + 11
    assert np.max(np.abs(tail)) > 1.e-5
    assert_array_equal(tail, baseline[-32:])


def test_undelivered_pressure_and_held_load(bank):
    receiver = ModalWindow(bank, delay_samples=8.5)
    force = np.array([2., -1.])
    receiver.observe(0, 4, [(0., force)])
    force[:] = 0.
    saved = receiver.checkpoint()
    assert np.any(saved.pending_pa)
    with pytest.raises(ValueError):
        saved.pending_pa[0] = 1.
    expected = receiver.observe(4, 128, CHANGES[1:])
    receiver.restore(saved)
    result = receiver.observe(6, 128, CHANGES[1:])
    assert_array_equal(result, expected[2:])
    other = ModalWindow(bank)
    with pytest.raises(ValueError):
        other.restore(saved)


def test_rejection_and_retry(bank, monkeypatch):
    receiver = ModalWindow(bank, delay_samples=9)
    receiver.observe(0, 4, CHANGES[:1])
    opening = receiver.checkpoint()

    def fail(*args):
        raise RuntimeError("injected readout failure")

    with monkeypatch.context() as patch:
        patch.setattr(modal_window, "numeric", fail)
        with pytest.raises(RuntimeError, match="injected"):
            receiver.observe(4, 100, CHANGES[1:])
    assert receiver.checkpoint() is opening
    expected = ModalWindow(bank, delay_samples=9).observe(0, 100, CHANGES)
    assert_array_equal(receiver.observe(4, 100, CHANGES[1:]), expected[4:])
    with pytest.raises(ValueError):
        receiver.observe(4, 100, CHANGES[1:])


@pytest.mark.parametrize("bad", [
    [(1., None)], [(3./SR, None)], [(8./SR, None)],
    [(6./SR, None), (6./SR, None)],
    [(4./SR, None), (5./SR, [1.])],
    [(4./SR, [np.nan, 0.])],
])
def test_refuse_unresolved_prefix(bank, bad):
    receiver = ModalWindow(bank)
    assert_array_equal(receiver.observe(0, 4), np.zeros(4))
    opening = receiver.checkpoint()
    with pytest.raises(ValueError):
        receiver.observe(4, 8, bad)
    assert receiver.checkpoint() is opening


def test_empty_bank():
    empty = np.empty(0)
    bank = ModalBank(
        empty, empty, empty, empty, np.empty((1, 0)), (), empty,
    )
    receiver = ModalWindow(bank, delay_samples=2.25)
    pressure = receiver.observe(0, 18, [(0., [2.])])
    assert_array_equal(pressure, np.zeros(18))


@pytest.mark.parametrize("delay", [-0.1, np.inf, np.nan])
def test_invalid_delay(bank, delay):
    with pytest.raises(ValueError):
        ModalWindow(bank, delay_samples=delay)
