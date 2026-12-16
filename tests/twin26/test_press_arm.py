"""Guard the boundary between original A04 kinematics and coupled pressing."""

import os
from pathlib import Path
import json

import h5py
import numpy as np
import pytest
from sensetwin.envs.sim2real_bench import resolve_task
from sensetwin.envs.sim2real_bench.current import execute
from sensetwin.envs.sim2real_bench.multimodal import press_data as press
from sensetwin.envs.sim2real_bench.multimodal.arm_pilots import protocol
from sensetwin.envs.sim2real_bench.multimodal.archive import pilot_layout, readback
from sensetwin.envs.sim2real_bench.multimodal.pipeline import collect, episodes, publish


def test_press_pilot_requires_explicit_case_zero(tmp_path):
    task = resolve_task("A04")
    assert pilot_layout(task) == ("button_displacement", 8, 1, ())
    assert pilot_layout(task, press.PILOT) == ("joint", 8, 8, (0, 1))
    assert protocol("A04", press.PILOT) is press
    with pytest.raises(ValueError, match="matching"):
        execute(task, tmp_path, arm_pilot=press.PILOT)
    with pytest.raises(ValueError, match="audited A04"):
        collect(task, tmp_path, case=1, arm_pilot=press.PILOT)
    with pytest.raises(ValueError, match="audited A04"):
        execute(task, tmp_path, case=1, collect=True, arm_pilot=press.PILOT)
    with pytest.raises(ValueError, match="Unexpected arm"):
        collect(resolve_task("A02"), tmp_path, arm_pilot=press.PILOT)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("collision", ["A04", "current.npz", "trial.npz"])
def test_reject_mixed_press_sources(tmp_path, collision):
    publish(tmp_path / "result.json", dict(arm_pilot=press.PILOT))
    (tmp_path / "arm.npz").touch()
    assert list(episodes(tmp_path, "A04", 0)) == [("case000", tmp_path, tmp_path / "arm.npz")]
    (tmp_path / collision).touch()
    with pytest.raises(ValueError, match="Ambiguous"):
        list(episodes(tmp_path, "A04", 0))


def test_inlay_height_chamfer_and_limits():
    R = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
    xy = np.array([[0.0, 0.0], [-3.0, 0.0], [-2.87, 0.0]])
    # Axis at exactly 90 degrees is a vertex of the cap's polygon.
    s = np.array([0.436, 0.025, 0.164]), R
    np.testing.assert_allclose(press.cap_gap(xy, s), [0.04, 0, 0.015], rtol=0, atol=1e-10)
    for y in (0.007, 0.030):
        with pytest.raises(ValueError, match="patch"):
            press.cap_gap(xy, (np.array([0.436, y, 0.164]), R))


def test_linkage_coordinate_uses_measured_angle():
    q = np.zeros((2, 13))
    q[1, 7] = 0.67856027
    result = press.joint8(q)
    assert result.shape == (2, 8)
    assert result[1, 7] == pytest.approx(0.017, abs=1.0e-8)
    assert result[0, 7] == pytest.approx(0.0872868)


requires_archive = pytest.mark.skipif(
    not os.getenv("SENSETWIN_A04_INSPECT"), reason="requires both inspected A04 runs"
)


@requires_archive
def test_whole_arm_and_native_score_agree():
    from scripts.inspect_twin26 import compare_press

    root = Path(os.environ["SENSETWIN_A04_INSPECT"])
    orig, arm = root / "unified-bead", root / "press-panda"
    check = compare_press(orig, arm)
    assert [e["step"] for e in check["events"]] == [62, 71, 245, 253, 259]
    assert 0 < check["max_travel_delta_mm"] < 0.006
    assert 0 < check["max_force_delta_N"] < 0.004
    for directory in (orig, arm):
        row = readback(directory / "shards/A04-case000.h5")
        assert not row["training_admitted"] and row["frames"] == 340
        if directory == arm:
            assert list(row["contacts"].values()) == [197, 197] and row["excluded"] == 0
            assert row["shape"]["tactile"] == [2, 3, 224, 224]
        else:
            assert not row["contacts"]


@requires_archive
def test_per_tick_recheck_rejects_modified_history():
    path = Path(os.environ["SENSETWIN_A04_INSPECT"]) / "press-panda/shards/A04-case000.h5"
    with h5py.File(path) as f:
        meta = json.loads(f.attrs["manifest"])["render"]
        ep = f["episode_0000"]
        mill = {k: v[:] for k, v in ep["native/mill"].items()}
        a = {k: v[:] for k, v in ep["native/press"].items()}
        T = np.stack(
            [ep["observation.sensors/depth:" + cam + "/camera_to_world_m"][:] for cam in press.CAMS[0]],
            axis=1,
        )
    press.decode(a, mill, meta, T)
    for key, loc, offset in [
        ("fed", (-1, -1), 1),
        ("pcm", (-1,), 1),
        ("state", (848, 3), 0.3),
        ("button", (254, 3), 1),
    ]:
        b = {**mill, key: mill[key].copy()}
        b[key][loc] += offset
        with pytest.raises(ValueError):
            press.decode(a, b, meta, T)
    for key, loc, offset in [
        ("actuation", (10, 1), 100),
        ("plunger", (3891, 1), 0.001),
        ("xyz", (3901, 0, 2), 0.00001),
        ("contacts", (0, 2), 0.1),
        ("loads", (3741, 1), 0.00001),
        ("clearance", (10, 1), -500),
    ]:
        b = {**a, key: a[key].copy()}
        b[key][loc] += offset
        with pytest.raises(ValueError):
            press.decode(b, mill, meta, T)
    T[90, 1, 0, 3] += 0.001
    with pytest.raises(ValueError, match="camera"):
        press.decode(a, mill, meta, T)
