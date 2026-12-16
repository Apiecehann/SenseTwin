"""Boundaries for the contact-v14 coupled arm and its independent native fixture."""

import numpy as np
import pytest

from sensetwin.envs.sim2real_bench import resolve_task
from sensetwin.envs.sim2real_bench.multimodal import pdu_data as pdu
from sensetwin.envs.sim2real_bench.multimodal.arm_pilots import protocol
from sensetwin.envs.sim2real_bench.multimodal.archive import pilot_layout
from sensetwin.envs.sim2real_bench.multimodal.geometry import exposure_clock
from sensetwin.envs.sim2real_bench.multimodal.pipeline import episodes, collect, publish


def test_pdu_requires_explicit_matching_task_and_case(tmp_path):
    t = resolve_task("T02")
    assert pilot_layout(t)[:3] == ("jaw_fixture", 6, 6)
    assert pilot_layout(t, pdu.PILOT)[:3] == ("joint", 8, 8)
    assert protocol("T02", pdu.PILOT) is pdu
    for code in ("T03", "O02", "O03", "O04"):
        with pytest.raises(ValueError, match="whole-arm"):
            pilot_layout(resolve_task(code), pdu.PILOT)
    with pytest.raises(ValueError, match="case 0"):
        collect(t, tmp_path, arm_pilot=pdu.PILOT, case=1)
    assert not list(tmp_path.iterdir())


def test_ambiguous_npz_never_overrides_fixture(tmp_path):
    (tmp_path / "arm.npz").touch()
    publish(tmp_path / "result.json", dict(arm_pilot=pdu.PILOT))
    assert list(episodes(tmp_path, "T02", 0)) == [("case000", tmp_path, tmp_path / "arm.npz")]
    (tmp_path / "trajectory.npz").touch()
    with pytest.raises(ValueError, match="Ambiguous"):
        list(episodes(tmp_path, "T02", 0))


def test_contact_selection_at_fractional_exposures():
    loads = np.zeros((200, 6))
    rows = np.array(
        [[65, 0, 0, 0, 3], [66, 1, 0, 0, 4], [132, 1, 0, 0, 5], [133, 1, 0, 0, 7], [199, 1, 0, 0, 8]], float
    )
    loads[65, 0] = 3
    loads[[66, 132, 133, 199], 1] = [4, 5, 7, 8]
    ticks = np.arange(4) * 2000 // 30
    chosen = pdu.sample_contacts(rows, ticks, loads)
    np.testing.assert_array_equal(chosen[:, [0, 1, 4]], [[1, 0, 3], [2, 1, 5]])
    loads[133, 1] = 0
    with pytest.raises(ValueError, match="loads differ"):
        pdu.sample_contacts(rows, ticks, loads)


def test_exposure_uses_completed_solve():
    t = np.ones((212, 2, 4))
    j = np.arange(len(t))
    t[:, :, :2] = (j * 2000 // 30 / 2000)[:, None, None]
    t[:, :, 2] = j[:, None] / 30
    assert exposure_clock(dict(source=pdu.SOURCE), t)
    t[1, 1, :2] += 1 / 2000
    assert not exposure_clock(dict(source=pdu.SOURCE), t)


@pytest.mark.parametrize("tick", [0, 65, 66, 132, 133, 199])
def test_pdu_sound_integrates_completed_contacts_only(tick):
    energy = np.zeros(14160)
    energy[tick] = 1.0
    energy[-1] = 1.0
    audio = pdu.acoustic_driver(energy)
    assert len(audio) == 212 * 1600
    assert np.flatnonzero(audio).tolist() == [(tick + 1) * 24]


def test_acoustic_driver_rejects_negative_or_nan_loads():
    loads = np.zeros((3, 6))
    loads[1, 5] = 1
    np.testing.assert_allclose(pdu.energy_samples(loads), [0, 1 / 50000, 0])
    for bad in (-1, np.nan):
        loads[2, 3] = bad
        with pytest.raises(ValueError, match="contact loads"):
            pdu.energy_samples(loads)


def test_cannot_resume_from_current_fixture(tmp_path):
    task = resolve_task("T02")
    p = tmp_path / "progress/T02.json"
    publish(
        p, dict(code=task.code, case=0, task_id=task.task_id, version=task.version, stage="fixture_readback")
    )
    baseline = p.read_bytes()
    root = tmp_path / "bundle"
    root.mkdir()
    with pytest.raises(ValueError, match="separate directories"):
        collect(task, tmp_path, root=root, resume=True, arm_pilot=pdu.PILOT)
    assert p.read_bytes() == baseline


def test_t02_no_relabel_of_failed_or_incompatible_score(tmp_path, monkeypatch):
    sha = "pdu-test"
    deps = {name: sha for name in pdu.INPUTS}
    files = {"team/tasks/T02/" + k: [0, v] for k, v in deps.items()}
    files["team/tasks/arm-t01-t05/fr3.xml"] = [0, sha]
    score = dict(
        split="development",
        key="easy-s1207-p1-00",
        seconds=7.08,
        passed=True,
        v11_pass=True,
        mode="normal",
        reason="seated",
        released=471,
        stable_frames=170,
        pre_depth=18.73,
        blade_margin=0.458,
    )
    metric = dict(
        physics=dict(sha256=deps, mujoco="3.12.0", numpy="1.26.4"),
        native_score=score,
        case=0,
        version="contact-v14",
        arm_pilot=pdu.PILOT,
        arm_model_sha256=sha,
        worker_sha256=sha,
        hz=2000,
        ticks=14160,
        replay_max_error=[0, 0, 0],
        passed=True,
        unintended_contacts={},
    )
    record = dict(
        code="T02",
        case=0,
        version="contact-v14",
        arm_pilot=pdu.PILOT,
        trajectory_sha256=sha,
        metrics_sha256=sha,
        passed=True,
    )
    monkeypatch.setattr(pdu, "read", lambda f: files if f == pdu.LOCK else metric)
    monkeypatch.setattr(pdu, "digest", lambda f: sha)
    assert pdu.check_evidence(tmp_path, record) == metric
    for mapping, key, wrong in (
        (score, "stable_frames", 169),
        (score, "blade_margin", -1),
        (metric["physics"], "mujoco", "3.3.7"),
        (metric["physics"], "numpy", "2.0"),
        (metric["physics"], "sha256", dict(deps, extra=sha)),
        (metric, "replay_max_error", [0, 0, 1]),
        (metric, "unintended_contacts", {"base": 1}),
        (record, "case", 1),
    ):
        before = mapping[key]
        mapping[key] = wrong
        with pytest.raises(ValueError):
            pdu.check_evidence(tmp_path, record)
        mapping[key] = before
