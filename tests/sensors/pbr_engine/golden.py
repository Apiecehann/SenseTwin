"""Tolerance-based PCM baseline for the acoustic canary suite.

The baseline is deliberately float32 PCM plus a small JSON header instead of
byte hashes: a hash changes with the BLAS, the numpy patch release, or the
CPU, while a 1e-6 absolute difference still catches a real physical change.
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess

import numpy as np

GOLDEN_VERSION = "13"
GOLDEN_SUPERSEDES = "12"
GOLDEN_PATH = Path(__file__).resolve().parent / "data" / "golden_v13.npz"
GOLDEN_V12_PATH = GOLDEN_PATH.with_name("golden_v12.npz")
GOLDEN_V11_PATH = Path(__file__).resolve().parent / "data" / "golden_v11.npz"
GOLDEN_V10_PATH = Path(__file__).resolve().parent / "data" / "golden_v10.npz"
GOLDEN_V9_PATH = Path(__file__).resolve().parent / "data" / "golden_v9.npz"
GOLDEN_V8_VERSION = "8"
GOLDEN_V8_PATH = Path(__file__).resolve().parent / "data" / "golden_v8.npz"
GOLDEN_V7_VERSION = "7"
GOLDEN_V7_PATH = Path(__file__).resolve().parent / "data" / "golden_v7.npz"
GOLDEN_V6_VERSION = "6"
GOLDEN_V6_PATH = Path(__file__).resolve().parent / "data" / "golden_v6.npz"
GOLDEN_V5_VERSION = "5"
GOLDEN_V5_PATH = Path(__file__).resolve().parent / "data" / "golden_v5.npz"
GOLDEN_V3_VERSION = "3"
GOLDEN_V3_PATH = Path(__file__).resolve().parent / "data" / "golden_v3.npz"
ATOL = 1e-6
RTOL = 1e-6


def _git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(__file__).resolve().parents[3],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def playback_canary(renderer, obs):
    """Observe Pa before float32 rounding for exact playback regression."""
    from unittest.mock import patch
    from audio_metrics import playback
    from sensetwin.sensors.audio.pbr_engine.render import pressure_budget
    from sensetwin.sensors.audio.pbr_engine.render.kernels import avalanche
    from sensetwin.sensors.audio.pbr_engine.render.rigid import finalize

    convert = pressure_budget.pressure_samples
    captured = []

    def observe(pressure):
        captured.append(np.array(pressure, copy=True))
        return convert(pressure)

    with (patch.object(finalize, "pressure_samples", observe),
          patch.object(avalanche, "pressure_samples", observe),
          patch.object(pressure_budget, "pressure_samples", observe)):
        samples = renderer.render_stream_window(obs)[0]
    pressure = captured[0]
    np.testing.assert_array_equal(samples, pressure.astype(np.float32))
    audio = playback(pressure)
    assert np.max(np.abs(audio)) < 1., "canary exceeds playback headroom"
    return audio.astype(np.float32)


def render_canaries(renderer) -> dict[str, np.ndarray]:
    from fixtures import golden_observations

    arrays = {}
    for name, obs in golden_observations().items():
        pcm = playback_canary(renderer, obs)
        if pcm.shape[0] == 1:
            pcm = pcm[0]
        arrays[name] = np.asarray(pcm, dtype="<f4")
    return arrays


def metadata(arrays: dict[str, np.ndarray]) -> dict:
    return {
        "golden_version": GOLDEN_VERSION,
        "supersedes_golden_version": GOLDEN_SUPERSEDES,
        "numpy_version": np.__version__,
        "scipy_version": _scipy_version(),
        "git_commit": _git_commit(),
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "names": sorted(arrays),
        "atol": ATOL,
        "rtol": RTOL,
    }


def _scipy_version() -> str:
    import scipy

    return scipy.__version__


def save_golden(
    arrays: dict[str, np.ndarray], path: Path = GOLDEN_PATH
) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {f"pcm_{name}": np.asarray(pcm, dtype="<f4")
               for name, pcm in arrays.items()}
    payload["meta_json"] = np.array(json.dumps(metadata(arrays)))
    np.savez_compressed(path, **payload)
    return path


def load_golden(path: Path = GOLDEN_PATH):
    with np.load(Path(path), allow_pickle=False) as data:
        meta = json.loads(str(data["meta_json"]))
        arrays = {
            key[len("pcm_"):]: np.asarray(data[key], dtype=np.float64)
            for key in data.files
            if key.startswith("pcm_")
        }
    return arrays, meta


def _check_names(actual, expected):
    actual_names = set(actual)
    expected_names = set(expected)
    if actual_names != expected_names:
        raise AssertionError(
            "canary set differs: "
            f"missing={sorted(expected_names - actual_names)}, "
            f"extra={sorted(actual_names - expected_names)}"
        )


def _check_samples(name, got, want, atol, rtol):
    if got.shape != want.shape:
        raise AssertionError(f"{name}: shape {got.shape} != {want.shape}")
    if not (np.isfinite(got).all() and np.isfinite(want).all()):
        raise AssertionError(f"{name}: waveform contains non-finite samples")
    return _check_difference(name, got, want, atol, rtol)


def _check_difference(name, got, want, atol, rtol):
    diff = float(np.max(np.abs(got - want), initial=0.))
    scale = float(np.max(np.abs(want), initial=0.))
    limit = atol + rtol * scale
    if diff > limit:
        raise AssertionError(
            f"{name}: max_abs_diff={diff:.3e} > {limit:.3e} "
            f"(peak={scale:.3e})"
        )
    return diff


def _measure(actual, expected, atol, rtol):
    worst = {}
    failures = []
    for name in sorted(expected):
        got = np.asarray(actual[name], dtype=np.float64)
        want = np.asarray(expected[name], dtype=np.float64)
        try:
            worst[name] = _check_samples(name, got, want, atol, rtol)
        except AssertionError as exc:
            failures.append(str(exc))
    return worst, failures


def compare(
    actual: dict[str, np.ndarray],
    expected: dict[str, np.ndarray],
    *,
    atol: float = ATOL,
    rtol: float = RTOL,
) -> dict[str, float]:
    _check_names(actual, expected)
    worst, failures = _measure(actual, expected, atol, rtol)
    if failures:
        raise AssertionError(
            f"canary PCM differs from {GOLDEN_PATH.name}:\n  "
            + "\n  ".join(failures)
        )
    return worst


def assert_matches(
    actual: dict[str, np.ndarray],
    path: Path = GOLDEN_PATH,
    *,
    atol: float = ATOL,
    rtol: float = RTOL,
) -> dict[str, float]:
    expected, meta = load_golden(path)
    try:
        return compare(actual, expected, atol=atol, rtol=rtol)
    except AssertionError as exc:
        raise AssertionError(
            f"{exc}\nGolden generated under numpy={meta.get('numpy_version')} "
            f"scipy={meta.get('scipy_version')} "
            f"recorded_commit={meta.get('git_commit')}; "
            "restore the pinned environment or re-baseline intentionally."
        ) from exc


def assert_canary(
    name: str,
    pcm: np.ndarray,
    path: Path = GOLDEN_PATH,
    *,
    atol: float = ATOL,
    rtol: float = RTOL,
) -> float:
    expected, meta = load_golden(path)
    if name not in expected:
        raise AssertionError(
            f"{name!r} missing from {path}; available={sorted(expected)}"
        )
    try:
        return compare(
            {name: pcm}, {name: expected[name]}, atol=atol, rtol=rtol
        )[name]
    except AssertionError as exc:
        raise AssertionError(
            f"{exc}\nGolden generated under numpy={meta.get('numpy_version')} "
            f"scipy={meta.get('scipy_version')} "
            f"recorded_commit={meta.get('git_commit')}; "
            "restore the pinned environment or re-baseline intentionally."
        ) from exc
