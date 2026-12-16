"""The independent O02 arm pilot must never alias the native six-axis jaw fixture."""

import numpy as np
import pytest

from sensetwin.envs.sim2real_bench import resolve_task
from sensetwin.envs.sim2real_bench.multimodal import dimm_data as arm
from sensetwin.envs.sim2real_bench.multimodal.archive import pilot_layout
from sensetwin.envs.sim2real_bench.multimodal.geometry import exposure_clock
from sensetwin.envs.sim2real_bench.multimodal.pipeline import collect, episodes, publish
from sensetwin.envs.sim2real_bench.current import execute


def test_dimm_arm_is_explicit_and_isolated(tmp_path):
    o = resolve_task("O02")
    assert pilot_layout(o)[:3] == ("jaw_fixture", 6, 6)
    assert pilot_layout(o, "fr3-dimm")[:3] == ("joint", 8, 8)
    with pytest.raises(ValueError, match="whole-arm"):
        pilot_layout(resolve_task("T02"), arm.PILOT)
    with pytest.raises(ValueError, match="only|Only"):
        execute(o, tmp_path, arm_pilot=arm.PILOT)
    for code in ("O03", "O04", "T03"):
        with pytest.raises(ValueError, match="Unexpected arm"):
            collect(resolve_task(code), tmp_path, arm_pilot=arm.PILOT)
    assert not list(tmp_path.iterdir())


def test_fixture_progress_cannot_be_relabelled_on_resume(tmp_path):
    task = resolve_task("O02")
    f = tmp_path / "progress/O02.json"
    publish(f, dict(code="O02", case=0, version=task.version, task_id=task.task_id, stage="fixture_readback"))
    (tmp_path / "bundle").mkdir()
    original = f.read_bytes()
    with pytest.raises(ValueError, match="separate directories"):
        collect(task, tmp_path, root=tmp_path / "bundle", resume=True, arm_pilot=arm.PILOT)
    assert f.read_bytes() == original
    assert not (tmp_path / "history").exists()


def test_arm_episode_refuses_mixed_or_unmarked_inputs(tmp_path):
    (tmp_path / "arm.npz").touch()
    publish(tmp_path / "result.json", {})
    with pytest.raises(ValueError, match="Ambiguous"):
        list(episodes(tmp_path, "O02", 0))
    publish(tmp_path / "result.json", dict(arm_pilot=arm.PILOT))
    assert list(episodes(tmp_path, "O02", 0)) == [("case000", tmp_path, tmp_path / "arm.npz")]
    (tmp_path / "demos").mkdir()
    with pytest.raises(ValueError, match="Ambiguous"):
        list(episodes(tmp_path, "O02", 0))


def test_closed_interval_never_reads_the_next_contact_solve():
    t = np.zeros((400, 39))
    rows = np.array(
        [[132, 1, 0, 0, 3], [133, 0, 0, 0, 7], [265, 0, 0, 0, 1], [265, 0, 0, 0, 3], [399, 1, 0, 0, 2]],
        dtype=float,
    )
    np.add.at(t[:, 15:17], tuple(rows[:, :2].astype(int).T), rows[:, 4])
    out = arm.index_contacts(rows, np.array([0, 133, 266, 400]), t)
    np.testing.assert_equal(out[:, 0], [1, 2, 2])
    np.testing.assert_equal(out[:, 4], [3, 1, 3])
    t[133, 15] = 0.0
    with pytest.raises(ValueError, match="load"):
        arm.index_contacts(rows, np.array([0, 133, 266, 400]), t)


def test_dimm_camera_uses_last_completed_tick():
    i = np.arange(arm.STEPS)
    sec = (i * 4000 // 30) / 4000
    timing = np.repeat(np.c_[sec, sec, i / 30, np.ones_like(i)][:, None, :], 2, axis=1)
    assert exposure_clock(dict(source=arm.SOURCE), timing)
    timing[1, 1, 1] += 0.00025
    assert not exposure_clock(dict(source=arm.SOURCE), timing)


@pytest.mark.parametrize("index", [0, 132, 133, 134, 265])
def test_dimm_audio_impulse_occurs_after_the_physics_tick(index):
    t = np.zeros((400, 39))
    t[index:, 22] = 5
    driver = arm.acoustic_driver(arm.energy_samples(t))
    if index == 0:
        assert not driver.any()
    else:
        np.testing.assert_array_equal(np.flatnonzero(driver), [(index + 1) * 12])
        assert driver[(index + 1) * 12] == pytest.approx(25 / 50000)
    t[index, 35] = -1.0
    with pytest.raises(ValueError, match="Invalid"):
        arm.energy_samples(t)


def test_dimm_requires_exact_scoring_and_torque_provenance(tmp_path, monkeypatch):
    arm_key = "team/tasks/arm-t01-t05/fr3.xml"
    metric = dict(
        case=0,
        version="depth-v4-1",
        arm_pilot=arm.PILOT,
        scene=dict(i=0, split="train"),
        native_score=dict(passed=True, released_tail=True, criteria={key: True for key in arm.CRITERIA}),
        solver="3.3.7",
        arm_model_sha256="valid",
        worker_sha256="valid",
        ticks=arm.TICKS,
        hz=4000,
        scoring_columns=list(range(39)),
        reference_max_error_by_column=[0.0] * 39,
        replay_max_error=[0.0, 0.0],
        unintended_contacts={},
        passed=True,
    )
    record = dict(
        code="O02",
        version="depth-v4-1",
        arm_pilot=arm.PILOT,
        case=0,
        trajectory_sha256="valid",
        metrics_sha256="valid",
        passed=True,
    )
    monkeypatch.setattr(arm, "read", lambda f: {arm_key: ["valid"]} if f == arm.LOCK else metric)
    monkeypatch.setattr(arm, "digest", lambda p: "valid")
    assert arm.check_evidence(tmp_path, record) == metric
    metric["replay_max_error"][0] = 1e-5
    with pytest.raises(ValueError, match="torque replay"):
        arm.check_evidence(tmp_path, record)
    metric["replay_max_error"][0] = 0.0
    metric["native_score"]["criteria"]["interlock"] = False
    with pytest.raises(ValueError, match="score"):
        arm.check_evidence(tmp_path, record)
    metric["native_score"]["criteria"]["interlock"] = True
    metric["scene"]["split"] = "test"
    with pytest.raises(ValueError, match="source"):
        arm.check_evidence(tmp_path, record)
