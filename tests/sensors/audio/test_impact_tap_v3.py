"""Guided Tap rejects hidden contacts and accounts for handle work."""

import numpy as np
import pytest

from scripts.impact_tap_v3 import clearance, validate
from scripts.impact_work import impact


def guided():
    trace = np.zeros((100, 27))
    trace[:, 6] = trace[:, 19] = 1
    trace[:, 2] = .1
    trace[10:40, -1] = 30
    handle = np.ones(len(trace))
    accel = (trace[:-1, -1] + handle[:-1]) / .1 - 9.81
    trace[:, 9] = np.r_[0., np.cumsum(accel)] / 6000 - 1.
    trace[1:, 2] += np.cumsum(trace[1:, 9]) / 6000
    return dict(trials=trace[None], handle_n=handle[None],
                masses=[.1, .45], dt=1 / 6000)


def test_handle_work():
    src = guided()
    assert validate(src)["max_balance_error_n"] < 1e-9
    segment = src["trials"][0, 10:41]
    event = impact(segment, src["dt"], .1, 0, src["handle_n"][0, 10:40])
    work = segment[-1, 2] - segment[0, 2]
    assert event["handle_work_j"] == pytest.approx(work)
    assert event["budget_j"] <= event["vertical_loss_j"] + work
    with pytest.raises(ValueError, match="momentum"):
        impact(segment, src["dt"], .1, 0)


def test_clearance():
    trace, = guided()["trials"]
    np.testing.assert_allclose(clearance(trace), trace[:, 2] - .039)


def test_extra_load():
    src = guided()
    src["trials"][0, 75, -1] = .001
    with pytest.raises(ValueError, match="uninterrupted"):
        validate(src)


def test_bad_balance():
    src = guided()
    src["handle_n"][0, 58] = 0
    with pytest.raises(ValueError, match="inconsistent|Inconsistent"):
        validate(src)
