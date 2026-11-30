"""Shared geometry, deterministic appearance and complete source resolution."""
import numpy as np
import pytest
from pathlib import Path
from pxr import Usd, Sdf
from deps.tabletop import tabletop_stage, MODELS, MATERIALS
from tools.preview_tabletop import render

pytestmark = pytest.mark.slow


def test_curated_tabletop_has_reproducible_rgb_and_geometry():
    first = render(0, 320, 240, "cpu")
    again = render(0, 320, 240, "cpu")
    varied = render(1, 320, 240, "cpu")
    np.testing.assert_array_equal(first[0], again[0])
    np.testing.assert_array_equal(first[1], again[1])
    np.testing.assert_array_equal(first[1], varied[1])  # Appearance must not alter geometry.
    assert np.mean(first[0] != varied[0]) > .01
    assert set(first[-1]["pixels"]) == set((*MODELS, *MATERIALS))
    assert min(first[-1]["pixels"].values()) >= 20
    assert np.isfinite(first[2][first[3]]).all()
    stage = Usd.Stage.Open(str(tabletop_stage(0)))
    for prim in stage.Traverse():
        for attribute in prim.GetAttributes():
            value = attribute.Get()
            if isinstance(value, Sdf.AssetPath) and value.path:
                assert value.resolvedPath and Path(value.resolvedPath).is_file(), value
