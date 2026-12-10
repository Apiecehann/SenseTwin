"""PCM regression gates for the physical canary set.

Every canary must match ``golden_v8`` bit-for-bit. The baseline was recorded
once, after the rail slab's free-edge activation was measured against v7, so
a canary that moves afterwards is a regression rather than a recorded
movement: the stage's movement table and its debt ledger are both empty, and
an unlisted move fails. A debt still reports as an expected failure until its
binding is repaid, so the ledger can carry one without hiding it.
"""
from __future__ import annotations

import numpy as np
import pytest

from debt_metrics import assert_entry
from fixtures import golden_observations, make_renderer, rail_observation
from golden import (
    GOLDEN_PATH,
    assert_canary,
    load_golden,
    render_canaries,
)
from golden_ledger import DEBT


@pytest.fixture(scope="module")
def rendered():
    return render_canaries(make_renderer())


@pytest.fixture(scope="module")
def expected():
    arrays, _ = load_golden(GOLDEN_PATH)
    return arrays


@pytest.mark.parametrize("name", sorted(golden_observations()))
def test_canary_waveforms_match_golden(name, rendered, expected):
    if name in DEBT:
        assert_entry(name, rendered[name], expected[name])
        pytest.xfail(f"scene debt, repay in S2: {DEBT[name]['reason']}")
    assert_canary(name, rendered[name])


def test_golden_covers_every_fixture(expected):
    assert set(expected) == set(golden_observations())


def test_debt_entries_are_complete():
    for name, entry in DEBT.items():
        assert entry["reason"].strip(), name
        assert entry["repay_in"] == "S2", name
        assert set(entry) == {
            "peak_db", "rms_db", "centroid_hz", "max_abs_diff",
            "reason", "repay_in",
        }, name


def test_the_guide_canary_renders_its_three_objects():
    """The rail family's canary renders as a group, not as two banks."""
    pcm, meta = make_renderer().render_mono_48k(rail_observation())
    assert "two_bank_reason" not in meta
    assert meta["contact_plan"] == "group"
    assert np.all(np.isfinite(pcm))
    assert float(np.max(np.abs(pcm))) < 1.0


def test_render_is_deterministic():
    first = render_canaries(make_renderer())["box_center"]
    second = render_canaries(make_renderer())["box_center"]
    assert first.dtype == second.dtype == np.dtype("float32")
    np.testing.assert_array_equal(first, second)


def test_golden_path_is_repo_relative():
    assert GOLDEN_PATH.is_file()
    assert GOLDEN_PATH.parent.name == "data"


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_nonfinite_waveform_fails_canary(bad):
    arrays, _ = load_golden()
    arrays["cup"][0] = bad
    with pytest.raises(AssertionError, match="cup: waveform contains non-finite"):
        assert_canary("cup", arrays["cup"])
