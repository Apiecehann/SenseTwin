"""A02 2F85 independent whole-arm pilot. Unit tests use no simulation bundle."""

import hashlib
from pathlib import Path
import os
import numpy as np
import pytest

from sensetwin.envs.sim2real_bench import resolve_task
from sensetwin.envs.sim2real_bench.current import execute
from sensetwin.envs.sim2real_bench.multimodal import bead_arm_data as bead
from sensetwin.envs.sim2real_bench.multimodal.arm_pilots import protocol
from sensetwin.envs.sim2real_bench.multimodal.archive import pilot_layout, readback
from sensetwin.envs.sim2real_bench.multimodal.pipeline import collect, episodes, publish


def test_bead_case_is_explicit(tmp_path):
    task = resolve_task("A02")
    assert pilot_layout(task) == ("bottle_velocity", 8, 3, ())
    assert pilot_layout(task, bead.PILOT) == ("joint", 8, 8, (0, 1))
    assert protocol("A02", bead.PILOT) is bead
    with pytest.raises(ValueError, match="matching"):
        execute(task, tmp_path, arm_pilot=bead.PILOT)
    with pytest.raises(ValueError, match="audited A02"):
        collect(task, tmp_path, case=1, arm_pilot=bead.PILOT)
    with pytest.raises(ValueError, match="audited A02"):
        execute(task, tmp_path, case=1, collect=True, arm_pilot=bead.PILOT)
    with pytest.raises(ValueError, match="Unexpected arm"):
        collect(resolve_task("A03"), tmp_path, arm_pilot=bead.PILOT)
    assert not list(tmp_path.iterdir())


def test_mixed_bead_raw_rejected(tmp_path):
    publish(tmp_path / "result.json", dict(arm_pilot=bead.PILOT))
    (tmp_path / "arm.npz").touch()
    assert list(episodes(tmp_path, "A02", 0)) == [("case000", tmp_path, tmp_path / "arm.npz")]
    (tmp_path / "A02/000").mkdir(parents=True)
    with pytest.raises(ValueError, match="Ambiguous"):
        list(episodes(tmp_path, "A02", 0))


def test_barrel_normals_preserve_24_facets():
    xy = np.array([[0, 0], [4, 0], [4, 6], [4, -6]])
    for side, sign in enumerate((1, -1)):
        s = np.r_[0, side, 0, sign * 25, -41, np.eye(3).ravel()]
        gap = bead.bottle_gap(xy, s)
        assert gap[0] == pytest.approx(0)
        assert gap[1] == pytest.approx(4 * np.tan(np.pi / 24))
        assert gap[2] == pytest.approx(gap[1]) and gap[3] == pytest.approx(gap[1])


@pytest.mark.parametrize("x,z", [(26, 0), (0, 25), (0, -35)])
def test_barrel_no_extrapolation(x, z):
    s = np.r_[0, 0, 0, 25, -41, np.eye(3).ravel()]
    with pytest.raises(ValueError, match="barrel"):
        bead.bottle_gap(np.array([[x, z]]), s)


def test_trigger_audits_pre_command_prefix():
    pcm = np.ones(648000, dtype="<i2")
    a = dict(
        decision_sample=290400,
        packet_count=60,
        command_sample=290880,
        prefix_sha256=hashlib.sha256(pcm[232800:290400].tobytes()).hexdigest(),
    )
    r = dict(pulses=[dict(start=4.85)], decisions=[dict(start=4.85, trigger_s=1.2, command_s=1.21)])
    pcm[290400] = 7
    np.testing.assert_array_equal(bead.verify_audio(pcm, r, a), [[232800, 290400, 290880]])
    pcm[290399] = 9
    with pytest.raises(ValueError, match="prefix"):
        bead.verify_audio(pcm, r, a)


def test_floor_exposure_and_ceil_action():
    np.testing.assert_array_equal(bead.command_ticks(4), [67, 134, 200, 267])
    a = dict(
        state=np.ones((200, 1)),
        ticks=np.array([66, 133]),
        loads=np.zeros((200, 5)),
        contacts=np.array([[65.0, 0, 0, 0, 1], [66.0, 0, 0, 0, 2], [132.0, 1, 0, 0, 3]]),
        surfaces=np.array([np.r_[k, i, 0, 25, -41, np.eye(3).ravel()] for k, i in [(65, 0), (132, 1)]]),
    )
    a["loads"][65, 2] = 1.0
    a["loads"][66, 2] = 2.0
    a["loads"][132, 3] = 3.0
    rows, index = bead.sample_contacts(a)
    assert set(index) == {(0, 0), (1, 1)}
    np.testing.assert_array_equal(rows[:, 4], [1, 3])
    a["surfaces"][0, 0] += 1
    with pytest.raises(ValueError, match="sync"):
        bead.sample_contacts(a)


@pytest.mark.skipif(
    not os.getenv("SENSETWIN_A02_INSPECT"), reason="requires two completed A02 inspection shards"
)
def test_both_native_and_2f85_archives():
    from scripts.inspect_twin26 import compare_beads

    root = Path(os.environ["SENSETWIN_A02_INSPECT"])
    rigid, arm = root / "unified-bead", root / "bead-lens"
    comparison = compare_beads(rigid, arm)
    assert comparison["release"]["before_opening"] == 0
    assert comparison["matched_targets"] > 0
    for directory in (rigid, arm):
        row = readback(directory / "shards/A02-case000.h5")
        assert not row["training_admitted"]
        assert row["frames"] == 404
        if directory == arm:
            assert all(x > 0 for x in row["contacts"].values()) and row["excluded"] == 0
            assert row["shape"]["tactile"] == [2, 3, 224, 224]
        else:
            assert not row["contacts"] and "bead_force_N" in row["shape"]
