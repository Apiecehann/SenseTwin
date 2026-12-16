"""Boundaries for wipe-v6, full-dynamics T03 pilot and causal sensing."""

import numpy as np
import pytest

from sensetwin.envs.sim2real_bench import resolve_task
from sensetwin.envs.sim2real_bench.multimodal import wipe_data as wipe
from sensetwin.envs.sim2real_bench.multimodal.arm_pilots import protocol
from sensetwin.envs.sim2real_bench.multimodal.archive import pilot_layout
from sensetwin.envs.sim2real_bench.multimodal.pipeline import collect, episodes, publish


def test_arm_is_separate_case_zero_only(tmp_path):
    task = resolve_task("T03")
    assert task.version == "wipe-v6"
    assert pilot_layout(task)[:3] == ("jaw_fixture", 14, 14)
    assert pilot_layout(task, wipe.PILOT)[:3] == ("joint", 8, 8)
    assert protocol("T03", wipe.PILOT) is wipe
    for code in ("T02", "O02", "O03", "O04"):
        with pytest.raises(ValueError, match="whole-arm"):
            protocol(code, wipe.PILOT)
    with pytest.raises(ValueError, match="case 0"):
        collect(task, tmp_path, case=1, arm_pilot=wipe.PILOT)
    assert not list(tmp_path.iterdir())
    (tmp_path / "arm.npz").touch()
    publish(tmp_path / "result.json", dict(arm_pilot=wipe.PILOT))
    assert list(episodes(tmp_path, "T03", 0)) == [("case000", tmp_path, tmp_path / "arm.npz")]
    (tmp_path / "trajectory.npz").touch()
    with pytest.raises(ValueError, match="Ambiguous"):
        list(episodes(tmp_path, "T03", 0))


def test_wipe_energy_includes_board_and_table_without_partial_window():
    loads = np.zeros((150, 7))
    loads[39, 6] = 1
    loads[40, 2] = 2
    loads[119, 3] = 4
    loads[120, 1] = 5
    energy = wipe.energy_samples(loads)
    pulses = wipe.acoustic_driver(energy)
    assert pulses.shape == (4800,)
    assert np.flatnonzero(pulses).tolist() == [1600, 1640]
    np.testing.assert_allclose(pulses[[1600, 1640]], np.array([1.0, 4.0]) / 50000)
    for invalid in (-1, np.inf, np.nan):
        loads[0, 0] = invalid
        with pytest.raises(ValueError, match="loads"):
            wipe.energy_samples(loads)


def test_only_finished_pad_solves_at_decision():
    loads = np.zeros((125, 7))
    rows = np.array([[39, 0, 0, 0, 3], [40, 1, 0, 0, 4], [79, 1, 0, 0, 1], [119, 0, 0, 0, 2]], float)
    loads[[39, 40, 79, 119], [0, 1, 1, 0]] = rows[:, 4]
    chosen = wipe.sample_contacts(rows, np.arange(4) * 40, loads)
    np.testing.assert_array_equal(chosen[:, [0, 1, 4]], [[1, 0, 3], [2, 1, 1]])
    loads[119, 0] = 0
    with pytest.raises(ValueError, match="loads differ"):
        wipe.sample_contacts(rows, np.arange(4) * 40, loads)


@pytest.mark.parametrize("fault", ["samples", "obs", "raw", "correction"])
def test_feedback_rejects_stale_or_advanced_reading(fault):
    score = dict(noise=6, wipe_noise=15, delay_ms=5)
    samples = np.concatenate([np.random.default_rng(i).normal(0, 0.035, (2, 2, 3)) for i in (6, 15)])
    obs = samples[[0, 0, 1, 2]]
    data = dict(
        samples=samples,
        obs=obs,
        pad=np.zeros((24, 2, 3)),
        A=np.tile(np.eye(3), (24, 1, 1)),
        raw=np.zeros((24, 13)),
        correction=np.zeros(2),
    )
    data["raw"][:, 8] = np.repeat(obs.sum(1)[:, 2], 6)
    wipe.check_feedback(data, score, 12)
    if fault == "raw":
        data["raw"][-1, 8] += 0.001
    else:
        data[fault][-1] += 0.001
    with pytest.raises(ValueError, match="feedback"):
        wipe.check_feedback(data, score, 12)


def test_each_stroke_is_required():
    score = dict(
        key="s1619-up-01",
        split="rapid",
        case="s1619-up-01-plane-coarse-event-full",
        surface="plane",
        condition="event",
        mode="full",
        path="angled",
        branch="two",
        delay_ms=5,
        passed=True,
        failure="",
        touches=2,
        peak_N=15,
        inbound=0.95,
        outbound=1,
        reversal=0.98,
        out_marks=4,
        return_marks=4,
        out_mm=156,
        back_mm=156,
        grasp_mm=6,
        grasp_deg=5,
        clearance_mm=98,
    )
    wipe.check_score(score)
    for key, value in dict(
        passed=False,
        split="holdout",
        peak_N=15.01,
        inbound=0.949,
        reversal=0.94,
        touches=1,
        path="neutral",
        return_marks=3,
        out_mm=145,
        grasp_deg=5.01,
        clearance_mm=50,
    ).items():
        with pytest.raises(ValueError, match="score"):
            wipe.check_score(dict(score, **{key: value}))
