"""Regression test for Sim-26 real-USD hot-swap override loader and blue scissor jack builder."""
from __future__ import annotations

import tempfile
from pathlib import Path

from pxr import Gf, Usd, UsdGeom, UsdPhysics

from sensetwin.envs.sim2real_bench.sim26_common import make_blue_scissor_jack_usd
from sensetwin.envs.sim2real_bench.usd_override import build_wrapped_real_usd, load_overrides


def test_override_yaml_covers_all_26_tasks() -> None:
    from sensetwin.envs.sim2real_bench.sim26_registry import sim26_all_tasks

    cfg = load_overrides()
    tasks = cfg.get("tasks", {})
    reg = sim26_all_tasks()
    assert len(tasks) == 26, f"Expected 26 tasks, got {len(tasks)}"
    assert set(tasks.keys()) == set(reg.keys()), f"YAML mismatch: {set(tasks.keys()) ^ set(reg.keys())}"


def test_blue_scissor_jack_usd_valid() -> None:
    jack_usd = make_blue_scissor_jack_usd(95.0, 10.0)
    st = Usd.Stage.Open(jack_usd)
    assert st is not None
    assert UsdGeom.GetStageUpAxis(st) == "Z"
    assert abs(float(UsdGeom.GetStageMetersPerUnit(st)) - 1.0) < 1e-6


def test_real_usd_hot_swap_normalizes_yup_cm_to_zup_grounded_m() -> None:
    with tempfile.TemporaryDirectory() as td:
        raw = Path(td) / "scanned_cube_cm_yup.usda"
        s = Usd.Stage.CreateNew(str(raw))
        UsdGeom.SetStageUpAxis(s, UsdGeom.Tokens.y)
        UsdGeom.SetStageMetersPerUnit(s, 0.01)  # centimeter scanner export
        root = UsdGeom.Xform.Define(s, "/ScannedObj")
        s.SetDefaultPrim(root.GetPrim())
        m = UsdGeom.Mesh.Define(s, "/ScannedObj/CubeMesh")
        pts = [
            (10, 5, -2), (14, 5, -2), (14, 9, -2), (10, 9, -2),
            (10, 5,  2), (14, 5,  2), (14, 9,  2), (10, 9,  2),
        ]
        m.CreatePointsAttr([Gf.Vec3f(*p) for p in pts])
        m.CreateFaceVertexCountsAttr([4] * 6)
        m.CreateFaceVertexIndicesAttr(
            [0, 3, 2, 1, 4, 5, 6, 7, 0, 1, 5, 4, 2, 3, 7, 6, 0, 4, 7, 3, 1, 2, 6, 5]
        )
        s.GetRootLayer().Export(str(raw))

        wrapped = build_wrapped_real_usd(
            task_id="3d_01_stack_blocks_three",
            slot_name="block_base",
            prim_name="BlockBase",
            real_usd_path=raw,
            spec={"scale": 1.0, "auto_ground_z0": True, "mass_kg": 0.048, "collider_approx": "convexHull"},
            anchor="bottom",
        )
        ws = Usd.Stage.Open(wrapped)
        assert ws is not None
        assert UsdGeom.GetStageUpAxis(ws) == "Z"
        assert abs(float(UsdGeom.GetStageMetersPerUnit(ws)) - 1.0) < 1e-6
        assert ws.GetDefaultPrim().HasAPI(UsdPhysics.RigidBodyAPI)
        bc = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
        bb = bc.ComputeWorldBound(ws.GetDefaultPrim()).ComputeAlignedBox()
        bmin, bmax = bb.GetMin(), bb.GetMax()
        assert abs(float(bmin[2])) < 1e-4, f"min_z expected 0.0, got {bmin[2]}"
        assert abs(float(bmax[2] - bmin[2]) - 0.040) < 1e-4
        assert abs(0.5 * float(bmin[0] + bmax[0])) < 1e-4
        assert abs(0.5 * float(bmin[1] + bmax[1])) < 1e-4


if __name__ == "__main__":
    test_override_yaml_covers_all_26_tasks()
    test_blue_scissor_jack_usd_valid()
    test_real_usd_hot_swap_normalizes_yup_cm_to_zup_grounded_m()
    print("ALL USD OVERRIDE & SCISSOR JACK TESTS PASSED!")
