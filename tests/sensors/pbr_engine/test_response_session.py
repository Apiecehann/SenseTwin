"""Transaction, diagnostics and endpoint storage for compiled sessions."""

from dataclasses import replace

import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.render.native_batch import numeric
from test_native_string import stream
from test_string_bridge import START
from test_string_session import path


@pytest.mark.parametrize("policy", ["A", "B", "full"])
def test_partitions(stream, policy):
    nuts, tips = path()
    stream.enable_response(policy, diagnostics=True)
    expected = stream.replay(0, nuts, tips)
    first = stream.render(0, nuts[:113], tips[:113])
    bad = nuts[113:300].copy()
    bad[-1] = -.001
    with pytest.raises(ValueError, match="absolute sample 299.*index 186"):
        stream.render(113, bad, tips[113:300])
    assert stream.position == 113
    last = stream.render(113, nuts[113:], tips[113:])
    assert first.closing == last.opening
    assert expected.closing == last.closing
    assert last.intervals.diagnostics.shape == (len(tips)-113, 15)
    np.testing.assert_array_equal(
        np.vstack((first.pressure_pa, last.pressure_pa)),
        expected.pressure_pa,
    )
    np.testing.assert_array_equal(
        np.vstack((first.intervals.rows, last.intervals.rows)),
        expected.intervals.rows,
    )
    np.testing.assert_allclose(last.tension_n, stream._state.bridge.tension_n)
    reference = stream._state.balance()
    np.testing.assert_allclose(last.closing.stored_j, reference.stored_j,
                               rtol=1e-13, atol=1e-22)


@pytest.mark.parametrize("policy", ["A", "B", "full"])
def test_observation_is_passive(stream, policy):
    nuts, tips = path()
    plain = stream.checkpoint().enable_response(policy)
    stream.enable_response(policy, diagnostics=True)
    observed = stream.render(0, nuts, tips)
    expected = plain.render(0, nuts, tips)
    np.testing.assert_array_equal(observed.pressure_pa, expected.pressure_pa)
    np.testing.assert_array_equal(observed.intervals.rows,
                                  expected.intervals.rows)
    assert observed.closing == expected.closing
    assert expected.intervals.diagnostics is None
    stats = observed.intervals.diagnostics
    np.testing.assert_array_equal(stats[:, 2], stats[:, 11:].sum(axis=1))
    assert stats[:, 11].any() == (policy == "full")
    assert stats[:, 10].any() == (policy == "B")


def test_delay(stream):
    nuts, tips = path()
    stream.enable_response()
    field = stream._state.field
    result = stream.render(0, nuts, tips)
    assert result.intervals.diagnostics is None
    speeds = result.intervals.rows[:, -1]
    expected = [field.advance([speed]) for speed in speeds]
    np.testing.assert_array_equal(result.pressure_pa, expected)
    plain = replace(result, intervals=tuple(result.intervals))
    assert result.audit() == plain.audit()


def test_crossing(stream):
    stream.enable_response()
    stream.render(0, np.zeros((3, 1)), [START]*3)
    with pytest.raises(ValueError, match="crossing.*sample 4.*index 1"):
        stream.render(3, np.zeros((2, 1)), [START, -START])
    assert stream.position == 3


def test_bad_wire_layout(stream):
    stream.enable_response()
    model = stream._response.model
    m, n = model.modes, model.dof
    offset = 3+5*n+2*m*m+(n-m)*(m+2)
    model.whole[offset] = 1e12
    with pytest.raises(ValueError, match="index 0"):
        stream.render(0, np.zeros((1, 1)), [START])
    assert stream.position == 0


def test_layout_rejected():
    args = [1, 1, 4, 1, 1, 2, 1, 30, 10, 0]
    for value in (1, 1.1, np.nan, np.inf, 2**31):
        with pytest.raises(ValueError):
            numeric(300, [value, *args[1:]], [0], 1)
