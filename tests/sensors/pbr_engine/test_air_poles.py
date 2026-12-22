"""Check exterior state and energy against midpoint dynamics."""

from types import SimpleNamespace

import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.render import response_session
from test_string_bridge import DT, START, Load, session


def _bank(count):
    grid = np.linspace(.1, 1., count)
    return SimpleNamespace(
        band_hz=[1000.],
        _w=5000 * grid,
        _d=100 * grid,
        _b=(2 + grid)[:, None, None],
        _x=(1e-6 * grid)[:, None],
        _v=(.01 * grid)[:, None],
        radiated_j=0.,
    )


def _check(bank, rows, state):
    x, v = bank._x.ravel(), bank._v.ravel()
    weights = bank._b.ravel()
    k = DT / 2 * bank._w**2
    radiation = 0.
    for work, speed in rows[:, -2:]:
        u = (v - k*x + DT/2*speed) / (1 + DT/2*(bank._d + k))
        np.testing.assert_allclose(work, DT*speed*(weights @ u), rtol=1e-12)
        radiation += DT * (weights @ (bank._d * u**2))
        x, v = x + DT*u, 2*u - v
    np.testing.assert_allclose(state[4:], np.r_[x, v, radiation], rtol=1e-12)


@pytest.mark.parametrize("count", [0, 1, 2, 3, 117, 118, 119, 511, 512])
def test_poles(monkeypatch, count):
    bank = _bank(count)

    def calibrate(data, paths, trace):
        return Load(bank, trace), np.array([[1., 0., 0., 0., 0., 0.]])

    monkeypatch.setattr(response_session, "calibrate", calibrate)
    live = session().enable_response()
    nuts = np.arange(1, 9)[:, None] * 1e-9
    tips = np.tile(START, (8, 1))
    block = live.render(0, nuts, tips)
    _check(bank, block.intervals.rows, live._response.model.state)
