"""Real-asset USD hot-swap override loader for SenseTwin Sim-26 Sim2Real transfer.

Allows swapping any procedural prop `.usda` in `sim2real_bench` with a scanned or CAD
real-world `.usd` / `.usda` / `.usdc` file simply by editing `configs/sim2real_usd_overrides.yaml`
(or setting `SENSETWIN_USD_OVERRIDES_YAML`), without changing any task code.

Features:
- Non-destructive USD reference composition (never mutates original real `.usd` assets)
- Automatic unit/scale handling (`scale` or `fit_extents_m`)
- Automatic bounding-box grounding (`anchor="bottom"` shifts XY center -> 0, min_Z -> 0;
  `anchor="center"` shifts XYZ bbox center -> 0) via `pxr.UsdGeom.BBoxCache`
- Automatic `UsdPhysics.RigidBodyAPI`, `MassAPI`, `CollisionAPI`, `MeshCollisionAPI`
  (`convexDecomposition` / `convexHull`) and `UsdPhysics.MaterialAPI` attachment
- Exposes per-slot metadata (`grasp_offset_local`, `pos_offset`, `mass_kg`, etc.) to controllers
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

import yaml

from sensetwin.paths import CONFIGS_DIR, REPO_ROOT

DEFAULT_OVERRIDE_YAML = CONFIGS_DIR / "sim2real_usd_overrides.yaml"
WRAPPER_OUT_DIR = REPO_ROOT / "assets" / "models" / "sim2real_bench" / "_real_overrides"

_YAML_CACHE: tuple[str, float, dict[str, Any]] | None = None


def override_config_path() -> Path:
    env_p = os.environ.get("SENSETWIN_USD_OVERRIDES_YAML", "").strip()
    if env_p:
        return Path(env_p)
    return DEFAULT_OVERRIDE_YAML


def load_overrides() -> dict[str, Any]:
    global _YAML_CACHE
    p = override_config_path()
    if not p.is_file():
        return {}
    mtime = p.stat().st_mtime
    key = str(p.resolve())
    if _YAML_CACHE is not None and _YAML_CACHE[0] == key and _YAML_CACHE[1] == mtime:
        return _YAML_CACHE[2]
    data = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        data = {}
    _YAML_CACHE = (key, mtime, data)
    return data


def get_prop_override_spec(task_id: str, slot_name: str) -> dict[str, Any]:
    """Return raw YAML override dict for `(task_id, slot_name)` (empty dict if unset)."""
    cfg = load_overrides()
    tasks = cfg.get("tasks", cfg)
    if not isinstance(tasks, dict):
        return {}
    t_cfg = tasks.get(task_id, {})
    if not isinstance(t_cfg, dict):
        return {}
    s_cfg = t_cfg.get(slot_name, {})
    if isinstance(s_cfg, str):
        return {"usd_path": s_cfg}
    return dict(s_cfg) if isinstance(s_cfg, dict) else {}


def get_grasp_offset(task_id: str, slot_name: str) -> tuple[float, float, float]:
    spec = get_prop_override_spec(task_id, slot_name)
    off = spec.get("grasp_offset_local", (0.0, 0.0, 0.0))
    if isinstance(off, (list, tuple)) and len(off) == 3:
        return (float(off[0]), float(off[1]), float(off[2]))
    return (0.0, 0.0, 0.0)


def _resolve_asset_path(raw_path: str) -> Path:
    p = Path(raw_path)
    if p.is_absolute():
        return p
    cand = (REPO_ROOT / p).resolve()
    if cand.exists():
        return cand
    cand2 = (override_config_path().parent / p).resolve()
    return cand2 if cand2.exists() else cand


def build_wrapped_real_usd(
    *,
    task_id: str,
    slot_name: str,
    prim_name: str,
    real_usd_path: Path,
    spec: dict[str, Any],
    anchor: str = "bottom",
    kinematic: bool = False,
) -> str:
    """Create a cached Newton-Warp-ready wrapper `.usda` referencing `real_usd_path`."""
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

    if not real_usd_path.is_file():
        raise FileNotFoundError(
            f"[usd_override] Real USD asset not found for {task_id}.{slot_name}: {real_usd_path}"
        )

    WRAPPER_OUT_DIR.mkdir(parents=True, exist_ok=True)
    sig_payload = {
        "real_usd": str(real_usd_path.resolve()),
        "real_mtime": real_usd_path.stat().st_mtime,
        "prim_name": prim_name,
        "anchor": anchor,
        "kinematic": bool(kinematic),
        "spec": spec,
    }
    sig = hashlib.sha1(json.dumps(sig_payload, sort_keys=True).encode("utf-8")).hexdigest()[:10]
    out_path = WRAPPER_OUT_DIR / f"{task_id}__{slot_name}__{sig}.usda"
    if out_path.is_file():
        return str(out_path)

    # Measure source bounding box & stage units
    src_stage = Usd.Stage.Open(str(real_usd_path))
    if src_stage is None:
        raise RuntimeError(f"[usd_override] Failed to open USD stage: {real_usd_path}")
    src_mpu = float(UsdGeom.GetStageMetersPerUnit(src_stage) or 1.0)
    src_up = str(UsdGeom.GetStageUpAxis(src_stage) or "Z").upper()

    bbox_cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
    src_root = src_stage.GetDefaultPrim()
    if not src_root or not src_root.IsValid():
        children = [c for c in src_stage.GetPseudoRoot().GetChildren() if c.IsValid()]
        src_root = children[0] if children else None

    if src_root is not None:
        bb = bbox_cache.ComputeWorldBound(src_root).ComputeAlignedBox()
        bmin = np.array(bb.GetMin(), dtype=float) if not bb.IsEmpty() else np.zeros(3)
        bmax = np.array(bb.GetMax(), dtype=float) if not bb.IsEmpty() else np.zeros(3)
    else:
        bmin = np.zeros(3)
        bmax = np.zeros(3)

    # Unit conversion + user scale
    raw_scale = spec.get("scale", 1.0)
    if isinstance(raw_scale, (list, tuple)) and len(raw_scale) == 3:
        scale_vec = [float(raw_scale[0]) * src_mpu, float(raw_scale[1]) * src_mpu, float(raw_scale[2]) * src_mpu]
    else:
        s = float(raw_scale) * src_mpu
        scale_vec = [s, s, s]

    extents = (bmax - bmin) * np.array(scale_vec, dtype=float)
    fit_ext = spec.get("fit_extents_m", None)
    if fit_ext is not None and np.all(extents > 1e-6):
        if isinstance(fit_ext, (list, tuple)) and len(fit_ext) == 3:
            for i in range(3):
                if fit_ext[i] is not None and float(fit_ext[i]) > 0.0:
                    scale_vec[i] *= float(fit_ext[i]) / float(extents[i])
        else:
            max_cur = float(np.max(extents))
            if max_cur > 1e-6:
                ratio = float(fit_ext) / max_cur
                scale_vec = [v * ratio for v in scale_vec]

    euler_deg = spec.get("euler_deg", [0.0, 0.0, 0.0])
    rx, ry, rz = [float(a) for a in euler_deg]
    if src_up == "Y" and spec.get("auto_y_to_z_up", True):
        rx += 90.0

    pos_off = spec.get("pos_offset", [0.0, 0.0, 0.0])
    ox, oy, oz = [float(v) for v in pos_off]

    # Build clean Z-up metersPerUnit=1 wrapper stage
    stage = Usd.Stage.CreateNew(str(out_path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)

    root_path = f"/{prim_name}"
    root = UsdGeom.Xform.Define(stage, root_path)
    stage.SetDefaultPrim(root.GetPrim())

    rb = UsdPhysics.RigidBodyAPI.Apply(root.GetPrim())
    rb.CreateKinematicEnabledAttr(bool(kinematic))
    if not kinematic and spec.get("mass_kg") is not None:
        mass_api = UsdPhysics.MassAPI.Apply(root.GetPrim())
        mass_api.CreateMassAttr(float(spec["mass_kg"]))

    # Reference the real asset under `/<prim_name>/RealAsset`
    ref_xf = UsdGeom.Xform.Define(stage, f"{root_path}/RealAsset")
    ref_prim = ref_xf.GetPrim()
    rel_or_abs = str(real_usd_path.resolve())
    ref_prim.GetReferences().AddReference(rel_or_abs)

    # First apply rotation + scale to compute post-transform world bbox for exact auto-grounding
    t_op = ref_xf.AddTranslateOp()
    t_op.Set(Gf.Vec3d(0.0, 0.0, 0.0))
    if abs(rx) > 1e-6 or abs(ry) > 1e-6 or abs(rz) > 1e-6:
        ref_xf.AddRotateXYZOp().Set(Gf.Vec3f(rx, ry, rz))
    if any(abs(v - 1.0) > 1e-6 for v in scale_vec):
        ref_xf.AddScaleOp().Set(Gf.Vec3f(*scale_vec))

    auto_ground = bool(spec.get("auto_ground_z0", True))
    if auto_ground:
        bc = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
        rbb = bc.ComputeWorldBound(ref_prim).ComputeAlignedBox()
        if not rbb.IsEmpty():
            rmin = rbb.GetMin()
            rmax = rbb.GetMax()
            cx = 0.5 * (float(rmin[0]) + float(rmax[0]))
            cy = 0.5 * (float(rmin[1]) + float(rmax[1]))
            if anchor == "center":
                cz = 0.5 * (float(rmin[2]) + float(rmax[2]))
            else:
                cz = float(rmin[2])
            t_op.Set(Gf.Vec3d(-cx + ox, -cy + oy, -cz + oz))
        else:
            t_op.Set(Gf.Vec3d(ox, oy, oz))
    else:
        t_op.Set(Gf.Vec3d(ox, oy, oz))

    # Optional friction physics material
    phys_mat = None
    fric = spec.get("friction", None)
    if isinstance(fric, (list, tuple)) and len(fric) >= 2:
        mat_prim = UsdShade.Material.Define(stage, f"{root_path}/OverridePhysMat")
        pm = UsdPhysics.MaterialAPI.Apply(mat_prim.GetPrim())
        pm.CreateStaticFrictionAttr(float(fric[0]))
        pm.CreateDynamicFrictionAttr(float(fric[1]))
        pm.CreateRestitutionAttr(float(fric[2]) if len(fric) >= 3 else 0.02)
        phys_mat = mat_prim

    # Ensure collision APIs on referenced meshes unless user disabled (`collider_approx: none`)
    approx = str(spec.get("collider_approx", "convexDecomposition")).strip()
    if approx.lower() != "none":
        for prim in stage.Traverse():
            if prim == root.GetPrim():
                continue
            # Strip nested RigidBodyAPI from referenced sub-prims so wrapper root owns the body
            if prim.HasAPI(UsdPhysics.RigidBodyAPI):
                prim.RemoveAPI(UsdPhysics.RigidBodyAPI)
            if prim.IsA(UsdGeom.Mesh):
                if not prim.HasAPI(UsdPhysics.CollisionAPI):
                    UsdPhysics.CollisionAPI.Apply(prim)
                mc = UsdPhysics.MeshCollisionAPI.Apply(prim)
                mc.CreateApproximationAttr(approx)
                if phys_mat is not None:
                    UsdShade.MaterialBindingAPI.Apply(prim).Bind(
                        phys_mat, UsdShade.Tokens.weakerThanDescendants, "physics"
                    )

    stage.GetRootLayer().Export(str(out_path))
    return str(out_path)


def resolve_prop_usd(
    task_id: str | None,
    slot_name: str | None,
    default_usd: str,
    *,
    prim_name: str,
    anchor: str = "bottom",
    kinematic: bool = False,
) -> str:
    """Return either `default_usd` or an auto-grounded wrapper around the configured real `.usd`."""
    if not task_id or not slot_name:
        return default_usd
    spec = get_prop_override_spec(task_id, slot_name)
    raw_usd = spec.get("usd_path")
    if not raw_usd:
        return default_usd
    real_path = _resolve_asset_path(str(raw_usd))
    return build_wrapped_real_usd(
        task_id=task_id,
        slot_name=slot_name,
        prim_name=prim_name,
        real_usd_path=real_path,
        spec=spec,
        anchor=anchor,
        kinematic=kinematic,
    )


# Imported lazily by build_wrapped_real_usd via numpy
import numpy as np  # noqa: E402
