"""Force, motion and energy checks for the opt-in Tap comparison."""

import numpy as np
import pytest

from scripts.impact_tap_v2 import (
    EFFICIENCY, RATE, compare, cylinder, synthesize, tap,
)
from scripts.impact_listening import energy


def capture():
    dt = 1 / 6000
    trace = np.zeros((90, 27))
    trace[:, 6] = trace[:, 19] = 1
    trace[:, 15] = .033
    trace[:, 9] = -1 + np.clip((np.arange(90) - 30) / 30, 0, 1) * 1.5
    trace[:, 2] = .077 + np.cumsum(trace[:, 9]) * dt
    trace[30:60, 22] = .003 * np.sin(np.arange(30) * np.pi / 15)
    masses = np.array([.31744105, .44874007])
    trace[30:60, -1] = masses[0] * (1.5 / (30 * dt) + 9.81)
    return dict(
        trials=trace[None], dt=dt, masses=masses,
        support_m=tap.BOARD_SIZE, support_prior="wood_medium",
        task="SenseTwin-Sonic-Tap-v0", device="cpu",
        seed=42, release_z_m=np.array([.077]),
    )


def test_shared_budget():
    source = capture()
    wave, (event,) = synthesize(source)
    assert not wave[:round(event["start_s"] * RATE)].any()
    assert 0 < energy(wave) <= EFFICIENCY * event["budget_j"] * 1.00001
    assert 0 < event["bending_j"] <= event["modal_work_j"] * 1.001e-5
    assert event["striker_j"] > 0
    assert event["translation_j"] > 0
    source["trials"][:, :, 22] = 0
    static, (other,) = synthesize(source)
    assert other["translation_j"] == 0
    assert not np.allclose(static, wave)


def test_compare():
    source = capture()
    pcm, metrics = compare(source)
    np.testing.assert_array_equal(pcm, compare(source)[0])
    before = metrics["v1"]["k_rms_dbfs"]
    assert metrics["v2"]["k_rms_dbfs"] == pytest.approx(before)
    assert metrics["axial_estimate_hz"] > RATE / 2


def test_reject_other_scene():
    source = capture()
    source["task"] = "SenseTwin-Sonic-Bounce-v0"
    with pytest.raises(ValueError, match="Tap"):
        synthesize(source)


def test_opposing_faces():
    pulse = np.zeros(100)
    pulse[25:60] = 1
    signal = cylinder(pulse)
    assert signal.max() > 0
    assert signal.sum() == pytest.approx(0, abs=1e-10)
