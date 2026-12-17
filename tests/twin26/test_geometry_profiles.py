"""Regression checks for the current single-order stack and free-hanging pitcher."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from sensetwin.envs.sim2real_bench.native_stack import fixed_row, verify_result
from sensetwin.envs.sim2real_bench.native_pitcher import configure_pitcher, swing_metrics
from sensetwin.envs.sim2real_bench.multimodal.pipeline import episodes


def test_single_painted_stack(tmp_path):
    path = tmp_path / "D01/s004a0"
    path.mkdir(parents=True)
    original = dict(task="D01", target="BRY", seed=8, poses=[[2, 3, 4], [5, 1, 8], [2, 6, 3]])
    row = fixed_row(original)
    assert row["target"] == "RYB" and original["target"] == "BRY"
    assert row["poses"] == original["poses"] and row["seed"] == original["seed"]
    (tmp_path / "plan.json").write_text(json.dumps({"D01": [["s004a0"]]}))
    (tmp_path / "paint.json").write_text(json.dumps({"s004a0": row}))
    result = dict(row=row, passed=True, metrics=dict(xy_mm=1.1, bad={}))
    (path / "result.json").write_text(json.dumps(result))
    score = verify_result(tmp_path, 0)
    assert score["accepted"] and len(score["paths"]) == 1
    (tmp_path / "score.json").write_text(json.dumps(score))
    assert list(episodes(tmp_path, "D01", 0)) == [("s004a0", path.resolve(), None)]
    result["row"] = original
    (path / "result.json").write_text(json.dumps(result))
    with pytest.raises(ValueError, match="disagree"):
        list(episodes(tmp_path, "D01", 0))
    with pytest.raises(ValueError, match="red, yellow, blue"):
        verify_result(tmp_path, 0)


def test_swing_uses_free_object_poses():
    x = np.zeros((210, 2, 7))
    x[..., 6] = 1
    x[31, 0, 0] = 0.010
    x[61, 0, 0] = -0.002
    x[31, 0, 4] = 0.5
    x[31, 0, 6] = np.sqrt(0.75)
    before = x.copy()
    r = swing_metrics(x, 30)
    assert r["from_release"]["tilt_deg"] == pytest.approx(60.0)
    assert r["from_release"]["x_mm"] == pytest.approx(12.0)
    assert r["after_one_second"]["x_mm"] == pytest.approx(2.0)
    assert r["last_five_seconds"]["tilt_deg"] == 0.0
    np.testing.assert_array_equal(x, before)


def test_only_the_target_peg_changes(monkeypatch):
    calls = []
    monkeypatch.setattr("sensetwin.sim.backends.newton_materials.bind_materials", calls.append)
    task = SimpleNamespace(task_id="3d_02_hang_mug", build_entities=lambda: {"rack": "fixture"},
                           controller_factory=lambda ctx: "controller")
    configure_pitcher(task)
    assert task.build_entities() == {"rack": "fixture"}
    assert calls == [{"*/MugRack/Collision/target*": {"condim": 6, "mu_rolling": 0.005}}]
    model = SimpleNamespace(geom_condim=[6], geom_friction=np.array([[3., 0.005, 0.005]]))
    ctx = SimpleNamespace(observation=SimpleNamespace(groups={"peg": {0}}),
                          sim=SimpleNamespace(physics_manager=SimpleNamespace(_solver=SimpleNamespace(mj_model=model))))
    assert task.controller_factory(ctx) == "controller"
    model.geom_friction[0, 2] = 0.00065
    with pytest.raises(ValueError, match="rolling resistance"):
        task.controller_factory(ctx)
