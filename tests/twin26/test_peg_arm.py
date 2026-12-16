"""Exercise A05 case isolation, native scoring and pre-action sensor clocks."""

import json
import os
from pathlib import Path

import h5py
import numpy as np
import pytest

from sensetwin.envs.sim2real_bench import resolve_task
from sensetwin.envs.sim2real_bench.current import execute
from sensetwin.envs.sim2real_bench.multimodal import peg_data as peg
from sensetwin.envs.sim2real_bench.multimodal.arm_pilots import protocol
from sensetwin.envs.sim2real_bench.multimodal.archive import pilot_layout, readback
from sensetwin.envs.sim2real_bench.multimodal.pipeline import collect, episodes, publish


def test_a05_preserves_fixture_and_limits_trial(tmp_path):
    task = resolve_task("A05")
    assert pilot_layout(task) == ("prescribed_tool", 16, 13, (2, 3))
    assert pilot_layout(task, peg.PILOT) == ("joint", 14, 14, (0, 1, 2, 3))
    assert protocol("A05", peg.PILOT) is peg
    with pytest.raises(ValueError, match="matching"):
        execute(task, tmp_path, arm_pilot=peg.PILOT)
    with pytest.raises(ValueError, match="case 0"):
        collect(task, tmp_path, case=1, arm_pilot=peg.PILOT)
    with pytest.raises(ValueError, match="case 0"):
        execute(task, tmp_path, case=1, collect=True, arm_pilot=peg.PILOT)
    with pytest.raises(ValueError, match="Unexpected arm"):
        collect(resolve_task("D06"), tmp_path, arm_pilot=peg.PILOT)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("collision", ["A05", "ukulele.npz", "trial.npz"])
def test_no_fixture_substitution(tmp_path, collision):
    publish(tmp_path / "result.json", dict(arm_pilot=peg.PILOT))
    (tmp_path / "arm.npz").touch()
    assert list(episodes(tmp_path, "A05", 0)) == [("case000", tmp_path, tmp_path / "arm.npz")]
    (tmp_path / collision).touch()
    with pytest.raises(ValueError, match="Ambiguous"):
        list(episodes(tmp_path, "A05", 0))


def test_require_measured_pick_at_actual_crossings():
    # A return over the string at a safe height is silent.
    x = np.ones(660) * 0.002
    x[peg.EVENTS] = -0.001
    x[561] = -0.001
    z = np.full(660, 0.074)
    z[561] = 0.10
    tip = (
        np.c_[x - 0.015 - 0.0024 * (0.092 + 0.154) / 0.337, np.full(660, 0.092), z] @ peg.BASIS.T + peg.ORIGIN
    )
    sweep = peg.plucks(tip)
    np.testing.assert_allclose(sweep[:, 2], 0.003, rtol=0, atol=1e-12)
    tip[105] = tip[104]
    with pytest.raises(ValueError, match="crossing"):
        peg.plucks(tip)


def test_peg_pitch_and_free_release():
    cfg = dict(slack=0.01, coupling=1.0, settling_cents=0.15)
    _, hz = peg.pitch(0.005, False, cfg)
    assert abs(1200 * np.log2(hz / 440) + 18) < 1e-9
    assert peg.pitch(0.71, False, cfg)[1] > hz
    assert peg.pitch(0.71, True, cfg)[1] > peg.pitch(0.71, False, cfg)[1]


@pytest.mark.skipif(not os.environ.get("SENSETWIN_A05_INSPECT"), reason="requires tx8 dual PiPER")
def test_peg_live_audio_and_actual_pad_history():
    from scripts.inspect_twin26 import compare_peg

    root = Path(os.environ["SENSETWIN_A05_INSPECT"])
    physical = root / "peg-piper"
    pair = compare_peg(root / "unified-bead", physical)
    assert pair["max_pick_error_mm"] < 1.0
    assert len(pair["events"]) == 4 and pair["peak_pcm_delta"] > 0
    raw = physical / "raw/A05"
    peg.check_evidence(raw, json.loads((raw / "result.json").read_bytes()))
    path = physical / "shards/A05-case000.h5"
    status = readback(path)
    assert status["frames"] == 658 and status["excluded"] == 0
    with h5py.File(path) as h:
        r = json.loads(h.attrs["manifest"])["render"]
        ep = h["episode_0000"]
        a = {k: v[:] for k, v in ep["native/peg"].items()}
        t = {k: v[:] for k, v in ep["native/tuning"].items()}
        T = np.stack(
            [ep["observation.sensors/depth:" + cam + "/camera_to_world_m"][:] for cam in peg.CAMS[1]], axis=1
        )
    x, y, rows = peg.decode(a, t, r, T)
    assert x.shape == y.shape == (658, 16)
    assert {int(k) for k in rows[:, 1]} == {0, 1, 2, 3}
    for k, loc, offset in [
        ("post", (105, 17), 0.002),
        ("loads", (190, 0), 0.3),
        ("reference", (33, 0), 0.01),
        ("state", (240, 9), 0.01),
        ("crossings", (2, 2), 0.0001),
        ("actuation", (11, 4), 100.0),
    ]:
        changed = {**a, k: a[k].copy()}
        changed[k][loc] += offset
        with pytest.raises(ValueError):
            peg.decode(changed, t, r, T)
    for k, loc in [
        ("pcm", (412000,)),
        ("fed", (2, 100)),
        ("substeps", (251, 4)),
        ("track", (600, 0)),
        ("listening_samples", (3, 2)),
    ]:
        changed = {**t, k: t[k].copy()}
        changed[k][loc] += 1
        with pytest.raises(ValueError):
            peg.decode(a, changed, r, T)
    T[11, 2, 2, 3] += 0.002
    with pytest.raises(ValueError, match="camera"):
        peg.decode(a, t, r, T)
