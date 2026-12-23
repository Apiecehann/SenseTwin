"""Check prescribed input and listening edits without a capture."""

import numpy as np
import pytest

from sensetwin.envs.sim2real_bench.aud05_law import K
from tests.envs.a05_interval import TARGET, drive, empirical
from tests.envs.a05_interval_mix import (
    DELAY, LEAD, LENGTH, SR, excerpts, plucks,
)


def test_semitone():
    model = empirical.settled(90)
    angles = np.array([0., 0., -0.5, -0.5, -1., -1., -1.5])
    exits = np.array([200, 600, 1000, 1200])
    nuts, info = drive(model, angles, 200, exits)
    wire = model.driven()
    target_n = (2 * np.pi * TARGET / K)**2 * wire.kg_per_m
    expected = target_n * (1 - 2 ** (-1 / 6))
    change = nuts[-1, 0] * wire.axial_rigidity_n / wire.length_m
    assert change == pytest.approx(expected)
    assert info["shaft_travel_rad"] * model.tension_n_rad == pytest.approx(
        expected
    )
    assert info["nominal_hz"][0] == pytest.approx(TARGET * 2 ** (-1 / 12))
    assert info["nominal_hz"][-1] == pytest.approx(TARGET)
    np.testing.assert_array_equal(nuts[399:600], nuts[399, 0])
    with pytest.raises(ValueError, match="descending source"):
        drive(model, -angles, 200, exits)


def test_edit():
    samples = np.arange(8 * SR, dtype=np.float32)
    starts = np.arange(4) * 2 * SR + LEAD
    pairs = np.column_stack([starts, starts + 1000])
    notes = excerpts(samples, pairs).reshape(4, LENGTH)
    np.testing.assert_array_equal(notes[:, LEAD], starts + DELAY)
    np.testing.assert_array_equal(notes[:, SR], starts + DELAY - LEAD + SR)
    np.testing.assert_array_equal(notes[:, [0, -1]], 0)
    with pytest.raises(ValueError, match="missing pluck"):
        plucks(samples, pairs, np.zeros((240, 5)), TARGET)
