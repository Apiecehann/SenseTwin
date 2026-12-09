"""PCM regression gates for the physical canary set."""
from __future__ import annotations

import numpy as np
import pytest

from fixtures import golden_observations, make_renderer
from golden import GOLDEN_PATH, assert_canary, load_golden, render_canaries


@pytest.fixture
def golden_renderer():
    return make_renderer()


def test_canary_waveforms_match_golden(golden_renderer):
    """Every canary matches the one-assumption baseline."""
    for name, pcm in render_canaries(golden_renderer).items():
        assert_canary(name, pcm)


def test_golden_covers_every_fixture():
    arrays, meta = load_golden(GOLDEN_PATH)
    assert set(arrays) == set(golden_observations())
    assert set(arrays) == set(meta["names"])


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
