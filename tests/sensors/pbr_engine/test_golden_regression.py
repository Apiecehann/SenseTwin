"""PCM regression gates for the physical canary set.

Canaries that have not moved must still match ``golden_v4`` bit-for-bit. A
canary that moved is a stage-1 debt: its measured move must be the one the
ledger records, and the test reports as an expected failure until stage 2
repays it. No new baseline is written.
"""
from __future__ import annotations

import numpy as np
import pytest

from debt_metrics import assert_entry
from fixtures import golden_observations, make_renderer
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
        pytest.xfail(f"stage-1 debt, repay in S2: {DEBT[name]['reason']}")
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
