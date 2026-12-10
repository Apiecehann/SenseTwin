"""The debt and the movement table are exactly the canaries that moved."""
from __future__ import annotations

import numpy as np
import pytest

from fixtures import golden_observations, make_renderer
from golden import GOLDEN_PATH, load_golden, render_canaries
from golden_ledger import DEBT
from stage2_movement import MEASURED, MOVEMENT


@pytest.fixture(scope="module")
def rendered():
    return render_canaries(make_renderer())


@pytest.fixture(scope="module")
def expected():
    arrays, _ = load_golden(GOLDEN_PATH)
    return arrays


def test_the_ledgers_cover_every_moved_canary(rendered, expected):
    moved = set()
    for name in expected:
        got = np.asarray(rendered[name], dtype=np.float64)
        want = np.asarray(expected[name], dtype=np.float64)
        if got.shape != want.shape or not np.allclose(
                got, want, atol=1.0e-6, rtol=1.0e-6):
            moved.add(name)
    # A measured movement has no stored v4 buffer to be "moved" from; its new
    # render is pinned by its own regression test instead.
    assert moved == set(DEBT) | (set(MOVEMENT) - MEASURED)


def test_no_new_golden_baseline_was_written():
    assert not (GOLDEN_PATH.parent / "golden_v5.npz").exists()


def test_every_fixture_is_rendered(rendered):
    assert set(rendered) == set(golden_observations())
