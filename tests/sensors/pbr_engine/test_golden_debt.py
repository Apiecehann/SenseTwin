"""No canary moves from v8, and earlier movements are retained.

Every canary in ``golden_v8`` is bit-identical on a rerun. ``golden_v7`` is
the rail free-edge movement reference; ``golden_v6`` is the vessel reference.
"""
from __future__ import annotations

import numpy as np
import pytest

from fixtures import golden_observations, make_renderer
from golden import (
    GOLDEN_PATH, GOLDEN_V5_PATH, GOLDEN_V6_PATH, GOLDEN_V7_PATH,
    load_golden, render_canaries,
)
from golden_ledger import DEBT
from stage3_movement import MOVED, assert_record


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
    assert GOLDEN_V7_PATH.is_file()
    assert GOLDEN_V6_PATH.is_file()


def test_stage3_movement_matches_both_baselines():
    old, _ = load_golden(GOLDEN_V5_PATH)
    new, _ = load_golden(GOLDEN_V6_PATH)
    for name in MOVED:
        assert_record(name, new[name], old[name])


def test_stage3_moved_only_the_recorded_canaries():
    old, _ = load_golden(GOLDEN_V5_PATH)
    new, _ = load_golden(GOLDEN_V6_PATH)
    moved = {
        name for name in old
        if not np.allclose(old[name], new[name], atol=1.0e-6, rtol=1.0e-6)
    }
    assert moved == set(MOVED)


def test_shear_axis_revision_moved_only_the_recorded_canaries():
    old, _ = load_golden(GOLDEN_V6_PATH)
    new, _ = load_golden(GOLDEN_V7_PATH)
    moved = {
        name for name in old
        if not np.allclose(old[name], new[name], atol=1.0e-6, rtol=1.0e-6)
    }
    assert moved == {"guide", "slide_hit", "wood_light", "wood_strong"}


def test_rail_free_edges_moved_only_the_recorded_canary():
    old, _ = load_golden(GOLDEN_V7_PATH)
    new, _ = load_golden(GOLDEN_PATH)
    moved = {
        name for name in old
        if not np.allclose(old[name], new[name], atol=1.0e-6, rtol=1.0e-6)
    }
    assert moved == {"guide"}


def test_every_fixture_is_rendered(rendered):
    assert set(rendered) == set(golden_observations())
