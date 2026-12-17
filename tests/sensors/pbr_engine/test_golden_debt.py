"""No canary moves from v11, and earlier movements are retained.

Every canary in ``golden_v11`` is bit-identical on a rerun. The v10-to-v11
movement is checked in both directions against its measured record, without
assuming which or how many canaries move. Earlier movement references remain:
``golden_v9`` is the modal-inertia reference, ``golden_v8`` is the rail
free-edge reference, ``golden_v7`` is the shear-axis reference and
``golden_v6`` is the vessel reference.
"""
from __future__ import annotations

import numpy as np
import pytest

from fixtures import golden_observations, make_renderer
from golden import (
    GOLDEN_PATH, GOLDEN_V3_PATH, GOLDEN_V5_PATH, GOLDEN_V6_PATH,
    GOLDEN_V7_PATH, GOLDEN_V8_PATH, GOLDEN_V9_PATH, GOLDEN_V10_PATH,
    load_golden,
)
from golden_ledger import DEBT
from stage3_movement import MOVED, assert_record
from v10_movement import MOVED as V10_MOVED
from v10_movement import assert_record as assert_v10_record
from v11_movement import MOVED as V11_MOVED
from v11_movement import assert_record as assert_v11_record


@pytest.fixture(scope="module")
def expected():
    arrays, _ = load_golden(GOLDEN_PATH)
    return arrays


def test_no_canary_moves_from_the_recorded_baseline(
        python_canaries, expected):
    moved = {
        name for name in expected
        if not np.array_equal(python_canaries[name], expected[name])
    }
    assert moved == set(), f"canaries moved from golden_v11: {sorted(moved)}"
    assert DEBT == {}, f"unresolved canary debt: {sorted(DEBT)}"


def test_the_previous_baseline_is_kept():
    for version in range(3, 11):
        path = GOLDEN_PATH.parent / f"golden_v{version}.npz"
        assert path.is_file(), path
    assert GOLDEN_V3_PATH == GOLDEN_PATH.parent / "golden_v3.npz"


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
    new, _ = load_golden(GOLDEN_V8_PATH)
    moved = {
        name for name in old
        if not np.allclose(old[name], new[name], atol=1.0e-6, rtol=1.0e-6)
    }
    assert moved == {"guide"}


def test_v10_inertia_movement_matches_both_baselines():
    old, _ = load_golden(GOLDEN_V9_PATH)
    new, meta = load_golden(GOLDEN_V10_PATH)
    assert meta["supersedes_golden_version"] == "9"
    for name in V10_MOVED:
        assert_v10_record(name, new[name], old[name])


def test_v10_inertia_moved_only_the_recorded_canaries():
    old, _ = load_golden(GOLDEN_V9_PATH)
    new, _ = load_golden(GOLDEN_V10_PATH)
    moved = {
        name for name in old
        if not np.array_equal(old[name], new[name])
    }
    assert moved == set(V10_MOVED)


def test_v11_radiation_movement_matches_both_baselines():
    old, _ = load_golden(GOLDEN_V10_PATH)
    new, meta = load_golden(GOLDEN_PATH)
    assert meta["supersedes_golden_version"] == "10"
    for name in V11_MOVED:
        assert_v11_record(name, new[name], old[name])


def test_v11_radiation_movement_record_is_bidirectional():
    old, old_meta = load_golden(GOLDEN_V10_PATH)
    new, new_meta = load_golden(GOLDEN_PATH)
    assert set(old) == set(new)
    assert old_meta["names"] == new_meta["names"]
    moved = {
        name for name in old
        if not np.array_equal(old[name], new[name])
    }
    assert moved == set(V11_MOVED)


def test_every_fixture_is_rendered(python_canaries):
    assert set(python_canaries) == set(golden_observations())
