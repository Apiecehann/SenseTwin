"""Independent session construction, storage and multiple arrivals."""

from dataclasses import replace

import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.render import string_session as ss
from sensetwin.sensors.audio.pbr_engine.render.compiled_model import (
    calibrate,
)
from test_string_archive import model
from test_string_bridge import BODY, PICK, START, WIRE
from test_string_session import DATA, DISTANCES, SOURCE, path


def test_calibration():
    fitted, filters = calibrate(DATA, DISTANCES, [[1.]])
    expected = ss.ExteriorState(DATA, [SOURCE])
    for key in ("_w", "_d", "_b"):
        np.testing.assert_allclose(getattr(fitted.state, key),
                                   getattr(expected, key), atol=1e-11)
    field = ss.ExteriorField(DATA, DISTANCES)
    for mic, _, delay, taps in field._paths:
        assert filters[mic, 0] == delay
        np.testing.assert_allclose(filters[mic, 1:], taps, atol=1e-11)


def test_multiple_receivers(monkeypatch):
    def forbidden(*args):
        pytest.fail("unexpected Python model computation")

    for name in ("ExteriorField", "ExteriorState", "Bridge"):
        monkeypatch.setattr(ss, name, forbidden)
    monkeypatch.setattr(ss._State, "balance", forbidden)
    stream = model(ss.StringSession).enable_response()
    nuts, tips = path()
    full = stream.replay(0, nuts, tips)
    assert full.opening.cavity_j[0] > 0
    first = stream.render(0, nuts[:170], tips[:170])
    last = stream.render(170, nuts[170:], tips[170:])
    joined = np.vstack((first.pressure_pa, last.pressure_pa))
    np.testing.assert_array_equal(joined, full.pressure_pa)
    assert joined.shape == (len(tips), 2)
    assert np.all(np.any(joined, axis=0))
    assert first.closing == last.opening
    assert last.closing == full.closing


def test_no_cavity():
    stream = ss.StringSession(
        BODY, [WIRE], PICK, START, exterior=DATA, sources=[SOURCE],
        outward_trace=[[1.]], distances_m=DISTANCES,
    ).enable_response()
    block = stream.render(0, *path())
    assert block.opening.cavity_j == block.closing.cavity_j == ()
    assert len(block.intervals[-1].acoustic_work_j) == 1
    assert block.closing.radiated_j > 0
    reference = stream._state.balance()
    np.testing.assert_allclose(block.closing.stored_j, reference.stored_j,
                               rtol=1e-13)


def test_invalid_calibration():
    with pytest.raises(ValueError):
        calibrate(DATA, DISTANCES*3, [[1.]])
    active = replace(DATA, force_impedance=-DATA.force_impedance)
    with pytest.raises(ValueError):
        calibrate(active, DISTANCES, [[1.]])
