"""Isolated force evidence and empirical plate listening regressions."""

import numpy as np
import pytest

from scripts.impact_listening import RATE, energy, replay


def release():
    dt = 1 / 6000
    x = np.zeros((90, 27))
    x[:, 6] = x[:, 19] = 1
    x[:, 15] = .01
    x[30:60, -1] = 30.981
    x[:, 9] = -1 + np.clip((np.arange(90) - 30) / 30, 0, 1) * 1.5
    x[:, 2] = .055 + np.cumsum(x[:, 9]) * dt
    return dict(trials=x[None], dt=dt, masses=(.1, 5.),
                support_m=(.28, .28, .02), support_prior="mineral_stone")


def test_replay():
    source = release()
    pressure, (entry,) = replay(source)
    assert not pressure[:round(entry["start_s"] * RATE)].any()
    assert 0 < energy(pressure) < entry["budget_j"]
    assert entry["radiated_j"] == pytest.approx(energy(pressure))
    np.testing.assert_array_equal(pressure, replay(source)[0])
    source["support_prior"] = "wood_medium"
    assert not np.allclose(pressure, replay(source)[0])


@pytest.mark.parametrize("column,value", [
    (2, .1), (15, np.nan), (-1, -1), (-1, 1000),
])
def test_reject_corruption(column, value):
    source = release()
    source["trials"][0, 42, column] = value
    with pytest.raises(ValueError):
        replay(source)


def test_no_pair():
    source = release()
    source["trials"][:, :, -1] = 0
    with pytest.raises(ValueError, match="No resolved strike"):
        replay(source)
