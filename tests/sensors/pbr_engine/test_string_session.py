"""Sample boundaries, calibrated pressure, work and detached restart."""

from dataclasses import replace

import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.core.constants import C_AIR, SR
from sensetwin.sensors.audio.pbr_engine.physics.cavity_modes import (
    CavityState, Rectangle, box_modes,
)
from sensetwin.sensors.audio.pbr_engine.physics.exterior import piston
from sensetwin.sensors.audio.pbr_engine.physics.exterior_fit import LossSource
from sensetwin.sensors.audio.pbr_engine.physics.string_bridge import Load
from sensetwin.sensors.audio.pbr_engine.render.exterior_field import (
    ExteriorField,
)
from sensetwin.sensors.audio.pbr_engine.render.string_session import (
    StringSession,
)
from test_string_bridge import BODY, END, PICK, START, WIRE


DISTANCES = np.array([[1.], [1.5]])
DATA = piston(np.linspace(100, 1000, 16), .1 / np.sqrt(np.pi),
              DISTANCES[:, 0])
SOURCE = LossSource("structural", "dry modal decay", False)


@pytest.fixture
def session():
    patch = Rectangle("wall", (0, 0, 0), (0, .1, .1))
    state = CavityState(box_modes((.4, .3, .2), 600, [patch]))
    trace = np.array([[3.]])
    stream = StringSession(
        BODY, [WIRE], PICK, START, exterior=DATA, sources=[SOURCE],
        outward_trace=trace, distances_m=DISTANCES,
        cavities=[Load(state, -trace)],
    )
    trace[:] = 0
    yield stream
    assert state.energy_j == 0


def path():
    tips = np.linspace(START, END, 193)[1:]
    tail = np.tile(END, (1800, 1))
    nuts = np.r_[np.zeros(192), np.linspace(0, .0006, 1440),
                 np.full(360, .0006)]
    return nuts[:, None], np.vstack((tips, tail))


def test_calibrated_flight():
    field = ExteriorField(DATA, DISTANCES)
    response = np.stack([field.advance([float(i == 0)])
                         for i in range(250)])
    first = np.argmax(response != 0, axis=0)
    np.testing.assert_array_equal(first, np.ceil(DISTANCES[:, 0] * SR / C_AIR))
    phase = np.outer(DATA.hz, np.arange(len(response))) / SR
    actual = np.exp(-2j * np.pi * phase) @ response
    np.testing.assert_allclose(actual, DATA.pressure_transfer[:, :, 0],
                               rtol=.005)
    np.testing.assert_allclose(response.sum(axis=0), 0, atol=1e-12)


def test_coherent_opposing_ports():
    data = replace(
        DATA, area_m2=np.repeat(DATA.area_m2, 2),
        pressure_transfer=np.repeat(DATA.pressure_transfer, 2, axis=2),
    )
    field = ExteriorField(data, np.repeat(DISTANCES, 2, axis=1))
    pressure = [field.advance([1., -1.]) for _ in range(250)]
    np.testing.assert_allclose(pressure, 0., atol=1e-12)


def test_sustained_tuning(session):
    result = session.render(0, *path())
    history = result.intervals
    end = result.closing
    assert result.pressure_pa.shape == (len(history), 2)
    assert np.all(np.any(result.pressure_pa[-300:], axis=0))
    assert any(np.any(s.pick_force_n) for s in history[:192])
    assert not any(np.any(s.pick_force_n) for s in history[192:])
    assert np.mean(result.tension_n) == pytest.approx(64.4, rel=.02)
    tuning = sum(s.tuning_work_j for s in history)
    assert tuning > .03
    work = tuning + sum(s.pick_work_j for s in history)
    loss = sum(s.damping_j + s.sliding_j for s in history)
    exterior = end.radiated_j + end.exterior_j
    assert end.radiated_j > 0
    assert end.cavity_j[0] > 0
    assert sum(s.acoustic_work_j[-1] for s in history) == pytest.approx(
        exterior, rel=1e-8, abs=1e-20,
    )
    total = end.mechanical_j + end.cavity_j[0] + exterior + loss
    assert total == pytest.approx(work, rel=1e-9)


def test_segmented_restart(session):
    nuts, tips = path()
    full = session.replay(0, nuts, tips)
    assert session.position == 0
    first = session.render(0, nuts[:96], tips[:96])
    assert not first.pressure_pa.any()
    saved = session.checkpoint()
    second = session.render(96, nuts[96:201], tips[96:201])
    last = session.render(201, nuts[201:], tips[201:])
    pieces = (first, second, last)
    joined = np.vstack([p.pressure_pa for p in pieces])
    np.testing.assert_array_equal(joined, full.pressure_pa)
    assert second.start_s == 96 / SR
    assert first.closing == second.opening
    assert second.closing == last.opening
    assert full.closing == last.closing
    second.pressure_pa[:] = 0
    first.intervals[-1].body_velocity[:] = 0
    tips[:96] = 0
    resumed = saved.render(96, nuts[96:], tips[96:])
    np.testing.assert_array_equal(resumed.pressure_pa, joined[96:])
    for a, b in zip(resumed.intervals, full.intervals[96:], strict=True):
        assert a.tuning_work_j == b.tuning_work_j
        assert a.acoustic_work_j == b.acoustic_work_j
        np.testing.assert_array_equal(a.pick_force_n, b.pick_force_n)
    assert resumed.closing == full.closing
    assert resumed.opening == first.closing


def test_rejection_is_atomic(session):
    nuts, tips = path()
    expected = session.replay(0, nuts[:400], tips[:400])
    with pytest.raises(ValueError, match="consecutive"):
        session.render(1, nuts, tips)
    with pytest.raises(ValueError, match="incomplete"):
        session.render(0, nuts[:-1], tips)
    with pytest.raises(ValueError, match="nonfinite"):
        session.render(0, [[np.nan]], [END])
    bad = nuts[:300].copy()
    bad[-1] = -.001
    with pytest.raises(ValueError, match="slack"):
        session.render(0, bad, tips[:300])
    assert session.position == 0
    actual = session.render(0, nuts[:400], tips[:400])
    np.testing.assert_array_equal(actual.pressure_pa, expected.pressure_pa)
    assert actual.closing == expected.closing


def test_invalid_field():
    with pytest.raises(ValueError, match="distance"):
        ExteriorField(DATA, -DISTANCES)
    with pytest.raises(ValueError, match="fit"):
        ExteriorField(DATA, DISTANCES * 3)
    with pytest.raises(ValueError, match="shape"):
        ExteriorField(replace(DATA, pressure_transfer=[]), DISTANCES)
