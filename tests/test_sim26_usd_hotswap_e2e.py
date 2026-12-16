"""Check standalone USD normalization for a scanned cube with a YAML override."""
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
        from sensetwin.envs.sim2real_bench.usd_override import resolve_prop_usd

        path = resolve_prop_usd("3d_01_stack_blocks_three", "block_top", str(raw_usd),
                                prim_name="BlockTop", anchor="bottom", kinematic=False)
        assert "_real_overrides" in str(path)
        assert Path(path).is_file()
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
