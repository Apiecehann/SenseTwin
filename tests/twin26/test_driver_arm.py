"""Guard the boundary between original O01 local mechanism and coupled grip."""

import os
from pathlib import Path
import json

import h5py
import numpy as np
import pytest
from sensetwin.envs.sim2real_bench import resolve_task
from sensetwin.envs.sim2real_bench.current import execute
from sensetwin.envs.sim2real_bench.multimodal import driver_data as driver
from sensetwin.envs.sim2real_bench.multimodal.arm_pilots import protocol
from sensetwin.envs.sim2real_bench.multimodal.archive import pilot_layout, readback
from sensetwin.envs.sim2real_bench.multimodal.pipeline import collect, episodes, publish


def test_driver_pilot_requires_explicit_case_zero(tmp_path):
    task = resolve_task("O01")
    assert pilot_layout(task) == ("tool_velocity", 2, 2, ())
    assert pilot_layout(task, driver.PILOT) == ("joint", 8, 8, (0, 1))
    assert protocol("O01", driver.PILOT) is driver
    with pytest.raises(ValueError, match="matching"):
        execute(task, tmp_path, arm_pilot=driver.PILOT)
    with pytest.raises(ValueError, match="audited O01"):
        collect(task, tmp_path, case=1, arm_pilot=driver.PILOT)
    with pytest.raises(ValueError, match="audited O01"):
        execute(task, tmp_path, case=1, collect=True, arm_pilot=driver.PILOT)
    with pytest.raises(ValueError, match="Unexpected arm"):
        collect(resolve_task("A02"), tmp_path, arm_pilot=driver.PILOT)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("collision", ["demos", "current.npz", "trial.npz"])
def test_reject_mixed_driver_sources(tmp_path, collision):
    publish(tmp_path / "result.json", dict(arm_pilot=driver.PILOT))
    (tmp_path / "arm.npz").touch()
    assert list(episodes(tmp_path, "O01", 0)) == [("case000", tmp_path, tmp_path / "arm.npz")]
    (tmp_path / collision).touch()
    with pytest.raises(ValueError, match="Ambiguous"):
        list(episodes(tmp_path, "O01", 0))


@pytest.mark.parametrize("n", [177, 716, 717, 970])
def test_complete_microphone_blocks(n):
    from scripts.verify_twin26_audio import tool_delivery

    sec, ticks, cmd, cut, blocks = driver.clock(n)
    assert sec[0] == 0.04 and len(sec) == n * 30 // 100 - 1
    assert np.all((ticks <= sec * 2000 + 1e-10) & (cmd >= sec * 2000 - 1e-10) & (cmd - ticks <= 1))
    assert np.all((blocks - 1) * 480 < cut) and np.all(blocks * 480 >= cut)
    assert np.all(blocks / 100 <= sec + 1e-10)
    assert tool_delivery(sec, True)["late_decisions"] == 0
    old = tool_delivery(sec - 1 / 150, False)
    assert old["max_wait_samples"] == 320 and old["late_decisions"] == len(sec) - len(sec) // 3
    with pytest.raises(ValueError, match="delivery"):
        tool_delivery(sec - 1 / 48000, True)


def test_handle_gap_and_projection_rejection():
    eq = driver.ConvexHull(
        np.array([[x, y, z] for x in (-10, 10) for y in (-19, 19) for z in (143, 190)])
    ).equations
    for side, sign in enumerate((1, -1)):
        surface = eq, np.array([0, 20 * sign, 167]), np.diag([1.0, -1.0, -1.0]), side
        np.testing.assert_allclose(driver.handle_gap(np.array([[0, 0], [2, -9]]), surface), 0.0, atol=1e-10)
        with pytest.raises(ValueError, match="grip patch"):
            driver.handle_gap(np.array([[12.0, 0.0]]), surface)


requires_archive = pytest.mark.skipif(
    not os.getenv("SENSETWIN_O01_INSPECT"), reason="requires both inspected O01 trajectories"
)


@requires_archive
def test_tool_and_arm_filtering():
    from scripts.inspect_twin26 import compare_driver
    from scripts.verify_twin26_audio import verify_source

    root = Path(os.environ["SENSETWIN_O01_INSPECT"])
    orig, arm = root / "unified-bead", root / "driver-panda"
    comparison = compare_driver(orig, arm)
    assert [e["step"] for e in comparison["events"]] == [24, 60, 89, 196, 202, 206]
    assert comparison["audio"]["heard_block"] == 676
    assert comparison["travel_mm"][0] < 7.5 <= comparison["travel_mm"][1]
    for folder in (orig, arm):
        f = folder / "shards/O01-case000.h5"
        row = readback(f)
        with h5py.File(f) as opened:
            result = verify_source(opened["episode_0000"], "O01")
        assert not row["training_admitted"]
        if folder == arm:
            assert list(row["contacts"].values()) == [214, 214] and row["excluded"] == 0
            assert row["shape"]["tactile"] == [2, 3, 224, 224]
            assert result["native_delivery"]["late_decisions"] == 0
        else:
            assert not row["contacts"] and row["frames"] == 213
            assert result["native_delivery"]["late_decisions"] == 142


@requires_archive
def test_tampered_arm_history_rejected():
    file = Path(os.environ["SENSETWIN_O01_INSPECT"]) / "driver-panda/shards/O01-case000.h5"
    with h5py.File(file) as f:
        meta = json.loads(f.attrs["manifest"])["render"]
        ep = f["episode_0000"]
        tool = {k: v[:] for k, v in ep["native/tool"].items()}
        a = {k: v[:] for k, v in ep["native/driver"].items()}
        T = np.stack(
            [ep["observation.sensors/depth:" + cam + "/camera_to_world_m"][:] for cam in driver.CAMS[0]],
            axis=1,
        )
    driver.decode(a, tool, meta, T)
    for key, loc in [
        ("observed", (93, 2)),
        ("pcm", (3100,)),
        ("pcm_cutoff", (3,)),
        ("blocks_needed", (4,)),
        ("solver", (1500, 0)),
        ("offset", (123,)),
    ]:
        b = {**tool, key: tool[key].copy()}
        b[key][loc] += 1
        with pytest.raises(ValueError):
            driver.decode(a, b, meta, T)
    for key, loc, offset in [
        ("reaction", (3000,), 1),
        ("surfaces", (94, 1, 0), 0.001),
        ("actuation", (1, 0), 100),
        ("action_ticks", (20,), 1),
        ("contacts", (0, 4), 0.001),
    ]:
        b = {**a, key: a[key].copy()}
        b[key][loc] += offset
        with pytest.raises(ValueError):
            driver.decode(b, tool, meta, T)
    T[11, 1, 0, 3] += 0.02
    with pytest.raises(ValueError, match="camera"):
        driver.decode(a, tool, meta, T)
