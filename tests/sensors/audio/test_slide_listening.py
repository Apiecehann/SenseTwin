"""Exercise the isolated sliding replay without requiring a GPU."""

import numpy as np
import pytest

from scripts.slide_listening import render


def stroke():
    rows = np.zeros((121, 10))
    rows[:, 0] = np.linspace(0.45, 0.5, len(rows))
    rows[:, 3] = 0.5
    rows[:, 6] = -0.2
    rows[:, 8] = 2
    return rows


def test_pass_work_and_replay():
    rows = stroke()
    audio, work = render(rows, 1 / 600)
    assert work.sum() == pytest.approx(0.01)
    assert len(audio) == 9600
    assert np.std(audio) > 0
    np.testing.assert_array_equal(render(rows, 1 / 600)[0], audio)
    rows[:, 6] *= 4
    np.testing.assert_allclose(render(rows, 1 / 600)[0], audio * 2)


def test_no_relative_motion_or_no_force_is_silent():
    rows = stroke()
    rows[:, 3] = rows[:, 0]
    assert not render(rows, 1 / 600)[0].any()
    rows = stroke()
    rows[:, 6:] = 0
    assert not render(rows, 1 / 600)[0].any()


@pytest.mark.parametrize("bad_force", [0.01, np.nan])
def test_bad_work_fails(bad_force):
    rows = stroke()
    rows[9, 6] = bad_force
    with pytest.raises(ValueError):
        render(rows, 1 / 600)
