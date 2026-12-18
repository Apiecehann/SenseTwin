"""End-to-end L40 physics test proving a raw custom real-world .usda (Y-up, cm units, off-center)
can be hot-swapped into 3d_01_stack_blocks_three purely via YAML override without touching task code!"""
from __future__ import annotations

import os
import tempfile
from pathlib import Path

from pxr import Gf, Usd, UsdGeom


def _make_raw_scan_cube_cm_yup(out_path: Path) -> None:
    """Create a deliberately unnormalized scanned-style 4 cm cube (Y-up, cm units, shifted off-origin)."""
    stage = Usd.Stage.CreateNew(str(out_path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y)
    UsdGeom.SetStageMetersPerUnit(stage, 0.01)  # centimeters!
    root = UsdGeom.Xform.Define(stage, "/ScannedWoodCube")
    stage.SetDefaultPrim(root.GetPrim())
    mesh = UsdGeom.Mesh.Define(stage, "/ScannedWoodCube/BodyMesh")
    # 4 cm x 4 cm x 4 cm cube shifted to (+10, +7, -5) in cm
    hx, hy, hz = 2.0, 2.0, 2.0
    cx, cy, cz = 10.0, 7.0, -5.0
    pts = [
        Gf.Vec3f(cx - hx, cy - hy, cz - hz),
        Gf.Vec3f(cx + hx, cy - hy, cz - hz),
        Gf.Vec3f(cx + hx, cy + hy, cz - hz),
        Gf.Vec3f(cx - hx, cy + hy, cz - hz),
        Gf.Vec3f(cx - hx, cy - hy, cz + hz),
        Gf.Vec3f(cx + hx, cy - hy, cz + hz),
        Gf.Vec3f(cx + hx, cy + hy, cz + hz),
        Gf.Vec3f(cx - hx, cy + hy, cz + hz),
    ]
    faces = [
        0, 3, 2, 1,  # -Z
        4, 5, 6, 7,  # +Z
        0, 1, 5, 4,  # -Y
        2, 3, 7, 6,  # +Y
        0, 4, 7, 3,  # -X
        1, 2, 6, 5,  # +X
    ]
    mesh.CreatePointsAttr(pts)
    mesh.CreateFaceVertexCountsAttr([4] * 6)
    mesh.CreateFaceVertexIndicesAttr(faces)
    stage.GetRootLayer().Export(str(out_path))


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="sim26_hotswap_e2e_") as td:
        tdir = Path(td)
        raw_usd = tdir / "scanned_real_cube_yup_cm.usda"
        _make_raw_scan_cube_cm_yup(raw_usd)
        override_yaml = tdir / "override.yaml"
        override_yaml.write_text(
            f"""tasks:
  3d_01_stack_blocks_three:
    block_top:
      usd_path: "{raw_usd}"
      mass_kg: 0.048
      friction: [1.10, 0.98, 0.01]
      collider_approx: convexHull
""",
            encoding="utf-8",
        )
        os.environ["SENSETWIN_USD_OVERRIDES_YAML"] = str(override_yaml)
        from sensetwin.envs.sim2real_bench.harness import run_benchmark_task
        from sensetwin.envs.sim2real_bench.sim26_tasks_3d_single import task_3d_01_stack_blocks_three

        task = task_3d_01_stack_blocks_three()
        ents = task.build_entities()
        swapped_usd = ents["block_top"].spawn.usd_path
        assert "_real_overrides" in str(swapped_usd), f"Expected wrapper override USD, got {swapped_usd}"
        rep = run_benchmark_task(task, out_dir=tdir / "run", headless=True, seed=42, tactile_type="xense")
        print(f"HOTSWAP_E2E_RESULT swapped_usd={swapped_usd} success={rep['success']} metrics={rep.get('metrics')}")
        return 0 if rep["success"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
