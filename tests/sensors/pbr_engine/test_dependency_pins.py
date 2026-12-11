"""The golden baseline must name the environment that produced it."""
from __future__ import annotations

from pathlib import Path
import tomllib

import numpy as np
import pytest

from golden import (
    ATOL, GOLDEN_PATH, GOLDEN_SUPERSEDES, GOLDEN_VERSION, RTOL, load_golden,
)

ROOT = Path(__file__).resolve().parents[3]
CONSTRAINTS = (
    ROOT / "sensetwin" / "sensors" / "audio" / "pbr_engine" / "constraints.txt"
)


def _pins() -> dict[str, str]:
    pins = {}
    for raw in CONSTRAINTS.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        name, sep, version = line.partition("==")
        assert sep == "==", f"constraint is not an exact pin: {raw!r}"
        pins[name] = version
    return pins


@pytest.mark.parametrize("package", ["numpy", "scipy"])
def test_pyproject_declares_runtime_dependencies(package):
    config = tomllib.loads((ROOT / "pyproject.toml").read_text("utf-8"))
    dependencies = config["project"]["dependencies"]
    assert any(item.startswith(package) for item in dependencies)


def test_constraints_pin_acoustic_dependencies():
    pins = _pins()
    assert pins["numpy"] == "2.5.5"
    assert pins["scipy"] == "1.18.1"
    assert pins["soundfile"] == "0.14.0"


def test_golden_metadata_matches_declared_constants():
    _, meta = load_golden(GOLDEN_PATH)
    pins = _pins()
    assert meta["numpy_version"] == pins["numpy"]
    assert meta["scipy_version"] == pins["scipy"]
    assert meta["golden_version"] == GOLDEN_VERSION
    assert meta["supersedes_golden_version"] == GOLDEN_SUPERSEDES
    assert meta["atol"] == ATOL
    assert meta["rtol"] == RTOL


def test_golden_contains_the_named_canaries():
    arrays, meta = load_golden(GOLDEN_PATH)
    assert set(arrays) == set(meta["names"])
    assert {"cup", "box_center", "wood_light", "tape"} <= set(arrays)


def test_golden_pcm_arrays_are_float32():
    with np.load(GOLDEN_PATH) as data:
        dtypes = {
            data[key].dtype
            for key in data.files
            if key.startswith("pcm_")
        }
    assert dtypes == {np.dtype("float32")}


@pytest.mark.parametrize("tolerance", [ATOL, RTOL], ids=["atol", "rtol"])
def test_golden_tolerance_stays_within_bounds(tolerance):
    assert 0 < tolerance < 1e-3


def test_golden_baseline_exists():
    assert GOLDEN_PATH.is_file()
