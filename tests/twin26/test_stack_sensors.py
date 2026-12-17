"""D01 held contact, contact-pair identity and shutter regression tests."""

import json
import os
from pathlib import Path

import h5py
import numpy as np
import pytest

from sensetwin.envs.sim2real_bench.multimodal import stack_data as stack
from sensetwin.envs.sim2real_bench.multimodal.archive import readback
from sensetwin.envs.sim2real_bench.multimodal.signals import organize


def test_cube_plane_chamfer_and_misses():
    xy = np.array([[0, 0], [19.2, 0], [19.6, 0], [18, 20.1]])
    gap = stack.cube_gap(xy, (np.array([0.0, 21.0, 0.0]), np.eye(3)))
    np.testing.assert_allclose(gap[:3], [0, 0, 0.4], atol=1.0e-8)
    assert np.isinf(gap[-1])
    with pytest.raises(ValueError, match="misses"):
        stack.cube_gap(xy, (np.array([80.0, 21.0, 0.0]), np.eye(3)))


def test_grasp_cannot_retrigger_impact_from_a_brief_unload():
    driver = np.zeros((48, 12, 3))
    driver[:, 0] = [1, 0.1, 0.045]
    driver[15:18, 0] = 0
    driver[18:23, 0, 0] = np.arange(1, 6) * 4.0
    driver[24:32, 0] = 0
    driver[33:, 9] = [7.0, 0.1, 0.0225]
    driver[38:, 10] = [9.0, 0.0, 0.0225]
    impacts = stack.impact_energy(driver)
    assert np.array_equal(np.argwhere(impacts > 0), [[24, 0], [25, 9]])
    assert impacts[25, 9] == pytest.approx(0.5 * 0.0225 * 0.1**2)
    changed = driver.copy()
    changed[33:] = 0
    np.testing.assert_array_equal(stack.impact_energy(changed)[:25], impacts[:25])
    changed[3, 0, 0] = -1
    with pytest.raises(ValueError):
        stack.impact_energy(changed)


def test_pre_action_exposure_includes_unloaded_samples():
    rows = np.array([[0, 0, 0, 0, 8], [7, 0, 0, 0, 16], [8, 0, 0, 0, 8], [9, 1, 0, 0, 16]], float)
    mean, window = stack.integrate(rows, {})
    np.testing.assert_array_equal(organize(mean, 2, False)[1], [[3, 0], [1, 2]])
    np.testing.assert_array_equal(window["samples"][:, 0], [0, 7, 8, 9])


@pytest.mark.skipif(not os.getenv("SENSETWIN_STACK_INSPECT"), reason="requires D01 Newton 240 Hz pilot")
@pytest.mark.parametrize("name", ["s000a00", "s000a01"])
def test_native_d01_pair(name):
    from scripts.verify_twin26_audio import verify_source

    root = Path(os.environ["SENSETWIN_STACK_INSPECT"])
    path = root / "shards" / f"D01-{name}.h5"
    status = readback(path)
    assert status["frames"] == 375 and status["excluded"] == 0
    with h5py.File(path) as f:
        e = f["episode_0000"]
        meta = json.loads(f.attrs["manifest"])
        assert meta["render"]["stack_profile"] == stack.PROFILE
        verify_source(e, "D01")
        a = {k: v[()] for k, v in e["native/stack"].items()}
        driver = a["driver"]
        assert driver.shape == (3008, 12, 3)
        expected = driver[:-8, :6, 0].reshape(375, 8, 2, 3).sum(3).mean(1)
        np.testing.assert_allclose(expected, e["native/normal_load_N"][:], atol=1.0e-8)
        carry = np.array([s.startswith("move_") for s in e["native/phase"].asstr()[:]])
        assert np.all(expected[carry] > 0)
        assert not a["impacts"][np.repeat(carry, 8)].any()
        assert np.count_nonzero(a["impacts"][:, 9:]) == 2
        assert not a["impacts"][:, 6:9].any()
        labels = meta["render"]["stack_labels"]
        assert np.array_equal(stack.acoustic_driver(a, labels), driver)
        a["contacts"][10, 15] += 1
        with pytest.raises(ValueError):
            stack.validate(a, 375)
