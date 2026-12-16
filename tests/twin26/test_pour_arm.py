"""The A01 free-pitcher probe stays distinct from the native process task."""

import json
import os
from pathlib import Path

import h5py
import numpy as np
import pytest
from scipy.spatial import ConvexHull

from sensetwin.envs.sim2real_bench import resolve_task
from sensetwin.envs.sim2real_bench.current import execute
from sensetwin.envs.sim2real_bench.multimodal import pour_data as pour
from sensetwin.envs.sim2real_bench.multimodal.arm_pilots import protocol
from sensetwin.envs.sim2real_bench.multimodal.archive import pilot_layout, readback
from sensetwin.envs.sim2real_bench.multimodal.pipeline import collect, episodes, publish


def test_process_and_measured_pour_are_separate(tmp_path):
    task = resolve_task("A01")
    assert pilot_layout(task) == ("flow_process", 4, 2, ())
    assert pilot_layout(task, pour.PILOT) == ("joint", 8, 8, (0, 1))
    assert protocol("A01", pour.PILOT) is pour
    with pytest.raises(ValueError, match="matching"):
        execute(task, tmp_path, arm_pilot=pour.PILOT)
    with pytest.raises(ValueError, match="case 0"):
        execute(task, tmp_path, case=1, collect=True, arm_pilot=pour.PILOT)
    with pytest.raises(ValueError, match="case 0"):
        collect(task, tmp_path, case=1, arm_pilot=pour.PILOT)
    with pytest.raises(ValueError):
        protocol("A04", pour.PILOT)
    (tmp_path / "arm.npz").touch()
    publish(tmp_path / "result.json", dict(arm_pilot=pour.PILOT))
    assert list(episodes(tmp_path, "A01", 0)) == [("case000", tmp_path, tmp_path / "arm.npz")]
    (tmp_path / "A01").mkdir()
    with pytest.raises(ValueError, match="Ambiguous"):
        list(episodes(tmp_path, "A01", 0))


@pytest.mark.parametrize("side", [0, 1])
def test_ear_rays_only_cover_real_surface(side):
    points = np.array([[x, y, z] for x in (-1, 1) for y in (-6, 6) for z in (-3, 3)], float)
    hull = ConvexHull(points).equations
    surface = ([hull], np.array([0, 14 * side - 7, 0]), np.eye(3), side)
    xy = np.array([[0, 0], [0.7, 2], [2, 0], [0, -4]])
    np.testing.assert_allclose(pour.ear_gap(xy, surface), [0, 0, 100, 100])
    with pytest.raises(ValueError, match="misses"):
        pour.ear_gap(xy[2:], surface)


@pytest.mark.skipif(not os.environ.get("SENSETWIN_A01_INSPECT"), reason="requires tx8 free pitcher")
def test_pour_recorded_pilot():
    from scripts.inspect_twin26 import compare_pour

    root = Path(os.environ["SENSETWIN_A01_INSPECT"])
    physical = root / "pour-panda"
    pair = compare_pour(root / "unified-bead", physical)
    assert pair["max_lip_error_mm"] < 0.1 and pair["replay_exact"]
    assert pair["audio_audit"]["complete"] == [12, 36]
    assert pair["audio_audit"]["muted"] == [None, None]
    assert pair["original"]["final_ml"] != pair["measured"]["final_ml"]
    raw = physical / "raw/A01"
    pour.check_evidence(raw, json.loads((raw / "result.json").read_bytes()))
    path = physical / "shards/A01-case000.h5"
    status = readback(path)
    assert status["frames"] == 36 and status["excluded"] == 0
    assert status["contacts"] == dict(pad_left=36, pad_right=36)
    with h5py.File(path) as h:
        ep = h["episode_0000"]
        r = json.loads(h.attrs["manifest"])["render"]
        a = {k: v[:] for k, v in ep["native/pour"].items()}
        t = {k: v[:] for k, v in ep["native/jet"].items()}
        T = np.stack(
            [ep["observation.sensors/depth:" + cam + "/camera_to_world_m"][:] for cam in pour.CAMS[0]], axis=1
        )
    ts, flow, x, y, rows, surfaces = pour.decode(a, t, r, T)
    assert x.shape == y.shape == (36, 8)
    assert len(surfaces) == 72 and len(rows) > 0
    assert ts[-1] == 36 / 30 and len(t["pcm"]) == (44 + 18) * 1600
    assert flow[-1, 0] > 0 and t["outlet_ml_s"][39:].sum() == 0
    assert not np.array_equal(x, y)
    for key, loc, diff in [
        ("pitch", 524, 0.1),
        ("state", (480, 14), 0.01),
        ("weight", 550, 0.01),
        ("actuation", (640, 3), 200),
        ("loads", (719, 0), 0.1),
        ("reference", (479, 0), 0.01),
        ("contacts", (3, 3), 50),
        ("ticks", 1, 1),
    ]:
        changed = {**a, key: a[key].copy()}
        changed[key][loc] += diff
        with pytest.raises(ValueError):
            pour.decode(changed, t, r, T)
    for key, loc in [
        ("pcm", 4300),
        ("pcm", -1),
        ("packets", (5, 90)),
        ("parcels", (1, 6)),
        ("outlet_ml_s", 8),
        ("levels", (1, 2)),
    ]:
        changed = {**t, key: t[key].copy()}
        changed[key][loc] += 1
        with pytest.raises(ValueError):
            pour.decode(a, changed, r, T)
    T[1, 1, 0, 3] += 0.01
    with pytest.raises(ValueError, match="wrist"):
        pour.decode(a, t, r, T)
