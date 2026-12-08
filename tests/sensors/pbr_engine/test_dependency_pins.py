"""The golden baseline must name the environment that produced it."""
from __future__ import annotations

from pathlib import Path
import tomllib

import numpy as np

from golden import ATOL, GOLDEN_PATH, RTOL, load_golden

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


def test_pyproject_declares_numpy_and_scipy():
    config = tomllib.loads((ROOT / "pyproject.toml").read_text("utf-8"))
    dependencies = config["project"]["dependencies"]
    assert any(item.startswith("numpy") for item in dependencies)
    assert any(item.startswith("scipy") for item in dependencies)


def test_constraints_pin_the_acoustic_stack():
    pins = _pins()
    assert pins["numpy"] == "2.5.3"
    assert pins["scipy"] == "1.18.1"
    assert pins["soundfile"] == "0.14.0"


def test_golden_records_the_pinned_versions():
    _, meta = load_golden(GOLDEN_PATH)
    pins = _pins()
    assert meta["numpy_version"] == pins["numpy"]
    assert meta["scipy_version"] == pins["scipy"]
    assert meta["golden_version"] == "1"
    assert meta["atol"] == ATOL
    assert meta["rtol"] == RTOL


def test_golden_contains_every_canary():
    arrays, meta = load_golden(GOLDEN_PATH)
    assert set(arrays) == set(meta["names"])
    assert {"cup", "box_center", "wood_light", "tape"} <= set(arrays)
    with np.load(GOLDEN_PATH) as data:
        dtypes = {
            data[key].dtype
            for key in data.files
            if key.startswith("pcm_")
        }
    assert dtypes == {np.dtype("float32")}


def test_golden_tolerances_are_finite_and_positive():
    assert 0 < ATOL < 1e-3
    assert 0 < RTOL < 1e-3
    assert GOLDEN_PATH.is_file()
