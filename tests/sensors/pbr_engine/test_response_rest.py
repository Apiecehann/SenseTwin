"""Compare rest blocks with unskipped single-interval strategy A."""

import numpy as np
import pytest

from test_native_string import stream
from test_string_bridge import START, WIRE


@pytest.fixture
def settled(stream):
    stream.enable_response(diagnostics=True)
    response = stream._response
    b = response.model
    b.state[b.count+3:] = 0.
    response.pending[2] = .125
    return stream


def bits(a, b):
    assert a.tobytes() == b.tobytes()


def decisions(block):
    return np.delete(block.intervals.diagnostics, (3, 4), axis=1)


def compare(session, nuts, tips):
    reference = session.checkpoint()
    result = session.render(0, nuts, tips)
    for i, tip in enumerate(tips):
        one = reference.render(i, nuts[i:i+1], [tip])
        bits(result.pressure_pa[i], one.pressure_pa)
        bits(result.intervals.rows[i], one.intervals.rows)
        bits(decisions(result)[i], decisions(one))
    assert result.closing == one.closing
    actual, expected = session._response, reference._response
    bits(actual.model.whole, expected.model.whole)
    bits(actual.model.state, expected.model.state)
    bits(actual.pending, expected.pending)
    assert session.position == reference.position == len(tips)
    return result


@pytest.mark.parametrize("travel", [-0., 1e-15])
def test_moving_tip_and_arrival(settled, travel):
    tips = np.linspace(START, 2*START, 23)
    nuts = np.zeros((len(tips), 1))
    nuts[-1] = travel
    result = compare(settled, nuts, tips)
    assert result.pressure_pa[2, 0] == .125
    assert np.all(result.intervals.rows[:-1, 3] == WIRE.preload_n)


def test_crossing_after_rest(settled):
    with pytest.raises(ValueError, match="crossing.*sample 3.*index 3"):
        settled.render(0, np.zeros((4, 1)), [START]*3 + [-START])
    assert settled.position == 0
    assert settled._response.pending[2] == .125


@pytest.mark.parametrize("index", range(6))
def test_residual_motion(settled, index):
    b = settled._response.model
    modal = b.whole[3+3*b.dof:]
    air = b.state[b.count+3:]
    poles = air[2*b.cavity:]
    targets = (modal, modal[b.dof:], air, air[b.cavity:],
               poles, poles[b.poles:])
    targets[index][0] = 1e-30
    compare(settled, np.zeros((7, 1)), [START]*7)
