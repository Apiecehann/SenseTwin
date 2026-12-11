"""Instrumented acceptance for SDT friction separation body decay.

The stub trace observes bridge control flow; it is not an acoustic SDT oracle.
Missing/duplicated DSP mutations must fail the same acceptance predicate that
accepts the production friction source.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

from sdt_stub.friction_harness import (
    LOADED_NORMAL,
    MASS,
    RHO,
    SEPARATED_NORMAL,
    FrictionBridge,
    build_library,
    cmake_available,
    contact_schedule,
    make_temp_directory,
    mutation_library,
)

pytestmark = pytest.mark.skipif(
    not cmake_available(), reason="cmake builds the instrumented SDT stub",
)


@pytest.fixture(scope="module")
def friction_bridge() -> FrictionBridge:
    return FrictionBridge(build_library(
        Path(__file__).resolve().parents[3] / "build" / "sdt-friction-decay",
    ))


def continuity_failure(body: np.ndarray) -> list[str]:
    if len(body) <= 1:
        return []
    expected = RHO * body[:-1, 1] + body[1:, 2] / MASS
    continuous = np.allclose(body[1:, 1], expected, rtol=1e-12, atol=1e-12)
    return [] if continuous else ["state-continuity"]


def decay_failures(body: np.ndarray, normal: np.ndarray) -> list[str]:
    separated = normal <= SEPARATED_NORMAL
    failures = []
    if np.any(body[separated, 2] != 0.0):
        failures.append("separation-force")
    decay_pairs = separated[1:] & separated[:-1]
    changes = np.diff(np.abs(body[:, 1]))[decay_pairs]
    if np.any(changes > 1e-12):
        failures.append("free-decay")
    return failures


def acceptance_failures(bridge: FrictionBridge,
                        normal: np.ndarray) -> list[str]:
    _, trace = bridge.render(normal)
    body = trace[trace[:, 0] == 1.0]
    failures = continuity_failure(body)
    if bridge.body_dsp_count() != len(normal):
        failures.append("dsp-count")
    if len(body) != len(normal):
        return failures
    return failures + decay_failures(body, normal)


def test_production_friction_passes_instrumented_acceptance(friction_bridge):
    normal = contact_schedule()
    assert acceptance_failures(friction_bridge, normal) == []
    assert np.any(np.abs(friction_bridge.render(normal)[1][:12, 2]) > 0.0)


@pytest.mark.parametrize(
    ("normal", "loaded"),
    [
        (0.0, False),
        (-1.0, False),
        (1.0e-7, False),
        (np.nextafter(1.0e-7, np.inf), True),
    ],
    ids=["zero", "negative", "floor", "above-floor"],
)
def test_separation_floor_and_one_dsp_per_sample(
        friction_bridge, normal, loaded):
    values = np.full(24, normal, dtype=np.float64)
    audio, trace = friction_bridge.render(values)
    assert friction_bridge.body_dsp_count() == len(values)
    assert np.all(np.isfinite(audio))
    assert np.all(trace[:, 0] == 1.0)
    if loaded:
        assert np.all(np.abs(trace[:, 2]) > 0.0)
        assert np.any(audio != 0.0)
    else:
        np.testing.assert_array_equal(trace[:, 2], 0.0)
        np.testing.assert_array_equal(audio, 0.0)


def test_zero_external_force_after_loading_freely_decays(friction_bridge):
    normal = np.concatenate((
        np.full(12, LOADED_NORMAL), np.zeros(48),
    ))
    _, trace = friction_bridge.render(normal)
    body = trace[trace[:, 0] == 1.0]
    tail = body[12:, 1]
    assert tail[0] != 0.0
    assert np.all(np.diff(np.abs(tail)) < 0.0)
    np.testing.assert_allclose(tail[1:], tail[:-1] * RHO, rtol=1e-12)
    np.testing.assert_array_equal(body[12:, 2], 0.0)


def test_recontact_continues_the_decayed_body_state(friction_bridge):
    normal = contact_schedule()
    _, trace = friction_bridge.render(normal)
    body = trace[trace[:, 0] == 1.0]
    expected = RHO * body[:-1, 1] + body[1:, 2] / MASS
    np.testing.assert_allclose(body[1:, 1], expected, rtol=1e-12, atol=1e-12)
    for start in (32, 64):
        assert body[start - 1, 1] != 0.0
        assert body[start, 2] != 0.0
        assert body[start, 1] == pytest.approx(
            RHO * body[start - 1, 1] + body[start, 2] / MASS,
            rel=1e-12, abs=1e-12,
        )


def test_prefix_and_repeated_renders_are_deterministic(friction_bridge):
    normal = contact_schedule()
    full_audio, full_trace = friction_bridge.render(normal)
    prefix = normal[:37]
    short_audio, short_trace = friction_bridge.render(prefix)
    repeat_audio, repeat_trace = friction_bridge.render(normal)
    np.testing.assert_array_equal(short_audio, full_audio[:len(prefix)])
    np.testing.assert_array_equal(short_trace, full_trace[:len(prefix)])
    np.testing.assert_array_equal(repeat_audio, full_audio)
    np.testing.assert_array_equal(repeat_trace, full_trace)


@pytest.mark.parametrize(
    "name", ["missing-separation-dsp", "double-dsp"],
)
def test_dsp_mutations_fail_production_acceptance(name):
    with make_temp_directory() as directory:
        bridge = mutation_library(Path(directory), name)
        try:
            failures = acceptance_failures(bridge, contact_schedule())
        finally:
            bridge.close()
        assert "dsp-count" in failures


def test_real_sdt_independent_decay_comparison_when_available(
        friction_bridge):
    configured = os.environ.get("PBR_REAL_SDT_LIB")
    if not configured:
        pytest.skip("PBR_REAL_SDT_LIB does not name a real SDT bridge")
    path = Path(configured)
    if not path.is_file():
        pytest.skip(f"real SDT bridge is unavailable: {path}")
    real = FrictionBridge(path, instrumented=False)
    normal = np.concatenate((np.full(12, LOADED_NORMAL), np.zeros(96)))
    stub_audio, _ = friction_bridge.render(normal)
    real_audio, _ = real.render(normal)
    stub_tail = np.abs(stub_audio[12:])
    real_tail = np.abs(real_audio[12:])
    assert np.max(stub_tail) > 0.0
    assert np.max(real_tail) > 0.0
    middle = len(real_tail) // 2
    assert np.sum(stub_tail[middle:] ** 2) < np.sum(stub_tail[:middle] ** 2)
    assert np.sum(real_tail[middle:] ** 2) < np.sum(real_tail[:middle] ** 2)
    repeat, _ = real.render(normal)
    np.testing.assert_array_equal(repeat, real_audio)
