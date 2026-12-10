"""No canary moves from the recorded baseline, and the older one is kept.

``golden_v5`` was recorded once, at the end of the stage that changed the
physics on purpose. Every canary in it is therefore bit-identical on a rerun,
and the ledger of anything that used to be allowed to move is empty; a move
that appears now is a regression. ``golden_v4`` stays in the tree as the
reference the stage's movements were measured against.
"""
from __future__ import annotations

import numpy as np
import pytest

from fixtures import golden_observations, make_renderer
from golden import GOLDEN_PATH, load_golden, render_canaries
from golden_ledger import DEBT


@pytest.fixture(scope="module")
def rendered():
    return render_canaries(make_renderer())


@pytest.fixture(scope="module")
def expected():
    arrays, _ = load_golden(GOLDEN_PATH)
    return arrays


def test_no_canary_moves_from_the_recorded_baseline(rendered, expected):
    moved = set()
    for name in expected:
        got = np.asarray(rendered[name], dtype=np.float64)
        want = np.asarray(expected[name], dtype=np.float64)
        if got.shape != want.shape or not np.allclose(
                got, want, atol=1.0e-6, rtol=1.0e-6):
            moved.add(name)
    assert moved == set(DEBT)


def test_the_previous_baseline_is_kept():
    assert (GOLDEN_PATH.parent / "golden_v4.npz").is_file()


def test_every_fixture_is_rendered(rendered):
    assert set(rendered) == set(golden_observations())
