"""A03 fixture and Panda must stay isolated, including the ambiguous first scene."""

from copy import deepcopy

import numpy as np
import pytest

from sensetwin.envs.sim2real_bench import resolve_task
from sensetwin.envs.sim2real_bench.current import execute
from sensetwin.envs.sim2real_bench.multimodal import can_data as can
from sensetwin.envs.sim2real_bench.multimodal.arm_pilots import protocol
from sensetwin.envs.sim2real_bench.multimodal.archive import pilot_layout
from sensetwin.envs.sim2real_bench.multimodal.pipeline import collect, episodes, publish


def test_distinct_a03_pilot(tmp_path):
    task = resolve_task("A03")
    assert pilot_layout(task) == ("jaw_fixture", 6, 6, (0, 1))
    assert pilot_layout(task, can.PILOT) == ("joint", 8, 8, (0, 1))
    assert protocol(task.code, can.PILOT) is can
    with pytest.raises(ValueError, match="Only matching"):
        execute(task, tmp_path, arm_pilot=can.PILOT)
    for case in (-1, 2):
        with pytest.raises(ValueError, match="audited A03"):
            collect(task, tmp_path, case=case, arm_pilot=can.PILOT)
        with pytest.raises(ValueError, match="audited A03"):
            execute(task, tmp_path, collect=True, case=case, arm_pilot=can.PILOT)
    for code in ("O03", "O04", "D05", "A02"):
        with pytest.raises(ValueError, match="Unexpected arm"):
            collect(resolve_task(code), tmp_path, arm_pilot=can.PILOT)
    assert not list(tmp_path.iterdir())


def test_a03_rejects_mixed_sources(tmp_path):
    (tmp_path / "arm.npz").touch()
    publish(tmp_path / "result.json", dict(arm_pilot=can.PILOT))
    assert list(episodes(tmp_path, "A03", 1)) == [("case001", tmp_path, tmp_path / "arm.npz")]
    (tmp_path / "A03/001").mkdir(parents=True)
    with pytest.raises(ValueError, match="Ambiguous"):
        list(episodes(tmp_path, "A03", 1))


def test_arm_does_not_replace_original_failure(tmp_path):
    task = resolve_task("A03")
    root = tmp_path / "bundle"
    root.mkdir()
    path = tmp_path / "progress/A03.json"
    publish(
        path,
        dict(
            case=0,
            code="A03",
            task_id=task.task_id,
            version=task.version,
            stage="expert_failed",
            expert=dict(passed=False),
        ),
    )
    before = path.read_bytes()
    with pytest.raises(ValueError, match="separate"):
        collect(task, tmp_path, root=root, resume=True, arm_pilot=can.PILOT)
    assert path.read_bytes() == before


def test_a03_grip_signal_is_measured_total_width():
    state = np.arange(30, dtype=float)[None, :]
    state[0, 7:9] = 0.025, 0.031
    np.testing.assert_allclose(can.joint8(state), [[0, 1, 2, 3, 4, 5, 6, 0.056]])


def trial():
    tests = dict.fromkeys(can.CHECKS, True)
    score = dict(passed=True, cans=[dict(tests=tests.copy(), passed=True) for i in range(3)])
    r = dict(score, seed=7190000, truth=[0, 1, 2], mode="normal", worst_overlap_mm=0.1, clips=[])
    audit = []
    for i, reason in enumerate(["drive", "flow", "rebounds"]):
        t = i * 270 + 106
        r["clips"].append(
            dict(slot=i, valid=True, pred=i, reason=reason, shake=t, stop=t + 45, decision=t + 49)
        )
        x = dict(dock=i, reason=reason, max_pcm16_delta=0)
        alt = dict(x) if i else dict(dock=None, reason="ambiguous", max_pcm16_delta=4)
        audit.append(
            dict(
                measured=x,
                measured_xyz=x.copy(),
                measured_gap=alt.copy(),
                nominal=alt,
                motion_cut=t + 22,
                stop=t + 45,
                decision=t + 49,
                first_pcm_change=(t + 22) * 1600 + 52,
            )
        )
    return dict(
        native_score=r,
        command_score=deepcopy(score),
        replay_max_error=[0.0] * 4,
        controller=dict(arm_rate=310, slide_rate=580, preload_m=0.00065, effort_limits=can.LIMIT.tolist()),
        audio_audit=audit,
    )


@pytest.mark.parametrize("key", ["native_score", "command_score"])
def test_all_original_checks_remain_mandatory(key):
    m = trial()
    can.check_trial(m, 0)
    m[key]["cans"][2]["tests"]["centered"] = False
    with pytest.raises(ValueError, match="checks"):
        can.check_trial(m, 0)
    del m[key]["cans"][2]["tests"]["centered"]
    with pytest.raises(ValueError, match="checks"):
        can.check_trial(m, 0)


@pytest.mark.parametrize(
    "key", ["decision", "motion_cut", "first_pcm_change", "stop", "measured_xyz", "measured_gap"]
)
def test_future_audio_and_ablation_mismatch_rejected(key):
    m = trial()
    a = m["audio_audit"][0]
    a[key] = None if key.startswith("measured") else 0
    with pytest.raises(ValueError, match="decision"):
        can.check_trial(m, 0)


def test_effort_replay_and_seed_required():
    m = trial()
    with pytest.raises(ValueError, match="scene"):
        can.check_trial(m, 1)
    m["replay_max_error"][2] = 1e-5
    with pytest.raises(ValueError, match="replay"):
        can.check_trial(m, 0)
