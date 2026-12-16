"""Exercise O05 case isolation, native scoring and pre-action sensor clocks."""

import json
import os
from pathlib import Path

import h5py
import numpy as np
import pytest

from sensetwin.envs.sim2real_bench import resolve_task
from sensetwin.envs.sim2real_bench.current import execute
from sensetwin.envs.sim2real_bench.multimodal import cell_data as cell
from sensetwin.envs.sim2real_bench.multimodal.arm_pilots import protocol
from sensetwin.envs.sim2real_bench.multimodal.archive import pilot_layout, readback
from sensetwin.envs.sim2real_bench.multimodal.pipeline import collect, episodes, publish


def test_o05_preserves_fixture_and_limits_trial(tmp_path):
    task = resolve_task("O05")
    assert pilot_layout(task) == ("jaw_fixture", 28, 28, (0, 1, 2, 3))
    assert pilot_layout(task, cell.PILOT) == ("joint", 14, 14, (0, 1, 2, 3))
    assert protocol("O05", cell.PILOT) is cell
    with pytest.raises(ValueError, match="matching"):
        execute(task, tmp_path, arm_pilot=cell.PILOT)
    with pytest.raises(ValueError, match="case 0"):
        collect(task, tmp_path, case=1, arm_pilot=cell.PILOT)
    with pytest.raises(ValueError, match="case 0"):
        execute(task, tmp_path, case=1, collect=True, arm_pilot=cell.PILOT)
    with pytest.raises(ValueError, match="Unexpected arm"):
        collect(resolve_task("D06"), tmp_path, arm_pilot=cell.PILOT)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("collision", ["trajectory.npz", "fixture.npz"])
def test_no_fixture_substitution(tmp_path, collision):
    publish(tmp_path / "result.json", dict(arm_pilot=cell.PILOT))
    (tmp_path / "arm.npz").touch()
    assert list(episodes(tmp_path, "O05", 0)) == [("case000", tmp_path, tmp_path / "arm.npz")]
    (tmp_path / collision).touch()
    with pytest.raises(ValueError, match="Ambiguous"):
        list(episodes(tmp_path, "O05", 0))


def test_cell_clock_uses_completed_contact_and_upcoming_target():
    assert len(cell.TICKS) == 184
    t = cell.FRAME * cell.RATE / 30
    assert np.array_equal(cell.TICKS, np.floor(t))
    assert np.array_equal(cell.AFTER, np.ceil(t))
    q = np.arange(32).reshape(2, 16)
    assert np.array_equal(cell.joint14(q), np.delete(q, [7, 15], axis=1))
    f = np.zeros((cell.N, 12))
    i = cell.TICKS[1]
    f[i - 1, 1] = 0.75
    f[i, 2] = 0.25
    f[i - 1, 8] = 1.2
    rows = np.array([[i - 1, 3, 0, 0, 0.75], [i, 2, 0, 0, 0.25]])
    np.testing.assert_array_equal(cell.contacts(rows, f), [[1, 3, 0, 0, 0.75]])
    f[i - 1, 1] += 1.0
    with pytest.raises(ValueError, match="force mismatch"):
        cell.contacts(rows, f)


@pytest.mark.parametrize("column", [1, 6, 8])
def test_cell_modal_causality(column):
    f = np.zeros((cell.N, 12))
    f[55, column] = 2.0
    f[6054:, column] = 3.0
    base = cell.audio(f)
    f[6054:, column] = 0.0
    muted = cell.audio(f)
    assert np.array_equal(base[: 6055 * 12], muted[: 6055 * 12])
    assert not np.array_equal(base, muted)
    assert np.count_nonzero(muted[: 56 * 12]) == 0


@pytest.mark.skipif(not os.environ.get("SENSETWIN_O05_INSPECT"), reason="requires tx8 O05 pilot")
def test_cell_recheck_live_trial():
    from scripts.inspect_twin26 import compare_cell

    root = Path(os.environ["SENSETWIN_O05_INSPECT"])
    physical = root / "cell-piper"
    pair = compare_cell(root / "unified-bead", physical)
    assert pair["measured"]["first"][0] and pair["measured"]["retry"][0]
    assert pair["peak_height_change_mm"] > 0 and len(pair["events"]) == 6
    raw = physical / "raw/O05"
    cell.check_evidence(raw, json.loads((raw / "result.json").read_bytes()))
    path = physical / "shards/O05-case000.h5"
    status = readback(path)
    assert status["frames"] == 184 and status["excluded"] == 0
    with h5py.File(path) as h:
        r = json.loads(h.attrs["manifest"])["render"]
        ep = h["episode_0000"]
        a = {k: v[:] for k, v in ep["native/cell"].items()}
        T = np.stack(
            [ep["observation.sensors/depth:" + cam + "/camera_to_world_m"][:] for cam in cell.CAMS[1]], axis=1
        )
    x, y, rows = cell.decode(a, r, T)
    assert x.shape == y.shape == (184, 16)
    assert {int(k) for k in rows[:, 1]} == {0, 1, 3}
    for key, loc, amount in [
        ("force", (cell.SPLIT + 3900, 8), 0.75),
        ("commands", (cell.SPLIT + 3500, 2), 0.001),
        ("reference", (10, 4), 0.01),
        ("velocity", (3, 19), 4.0),
        ("actuation", (60, 5), 100.0),
        ("contacts", (0, 4), 0.1),
        ("action_ticks", (50,), -1),
        ("ticks", (100,), 1),
        ("state", (cell.SPLIT + 1 + 20 * 515, 7), 0.01),
    ]:
        changed = {**a, key: a[key].copy()}
        changed[key][loc] += amount
        with pytest.raises(ValueError):
            cell.decode(changed, r, T)
    with pytest.raises(ValueError, match="verdict"):
        cell.decode(a, dict(r, first=[0.0] + r["first"][1:]), T)
    T[7, 1, 0, 3] += 0.001
    with pytest.raises(ValueError, match="wrist"):
        cell.decode(a, r, T)
