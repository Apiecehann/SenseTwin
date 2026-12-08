"""Evidence file discovery and path resolution."""
from __future__ import annotations

import ast
import csv
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any

from .regex import _SLIDE_PROFILE_RE


def _extract_usda_span_m(usda_path: Path) -> float | None:
    if not usda_path.is_file():
        return None
    full_txt = usda_path.read_text(encoding="utf-8", errors="ignore")
    m = _SLIDE_PROFILE_RE.search(full_txt)
    if m:
        try:
            pts = ast.literal_eval(m.group(1))
            if isinstance(pts, (list, tuple)) and len(pts) >= 2:
                coords = []
                for pt in pts:
                    if not isinstance(pt, (list, tuple)) or len(pt) < 2:
                        return None
                    x, y = float(pt[0]), float(pt[1])
                    if not (math.isfinite(x) and math.isfinite(y)):
                        return None
                    coords.append((x, y))
                arc = sum(
                    math.hypot(coords[i + 1][0] - coords[i][0], coords[i + 1][1] - coords[i][1])
                    for i in range(len(coords) - 1)
                )
                if math.isfinite(arc) and arc > 0.02:
                    return float(arc)
        except (ValueError, SyntaxError, TypeError, IndexError):
            return None
    return None

def _find_evidence_files(canonical_root: Path, row: dict[str, Any]) -> dict[str, Path]:
    if isinstance(row.get("evidence_files"), dict):
        return {k: Path(v) for k, v in row["evidence_files"].items() if v and Path(v).is_file()}

    scene_id = str(row.get("id", ""))
    variant = str(row.get("evidence_variant") or row.get("variant", ""))
    ev_dir = Path(row["evidence_dir"]) if row.get("evidence_dir") else (canonical_root / scene_id / "evidence")
    if not ev_dir.is_dir() and row.get("video"):
        vid_ev = Path(str(row["video"])).resolve().parent / "evidence"
        if vid_ev.is_dir():
            ev_dir = vid_ev
    if len(variant) != 1 and row.get("video"):
        v_stem = Path(str(row["video"])).stem.split("_")[0]
        if len(v_stem) == 1 and v_stem.isalpha():
            variant = v_stem

    found: dict[str, Path] = {}
    if not ev_dir.is_dir():
        return found
    cfg_p = ev_dir / f"{variant}_config.json" if variant else Path("/nonexistent_cfg.json")
    if cfg_p.is_file():
        found["config_json"] = cfg_p
    else:
        tmpl_cfgs = sorted(ev_dir.glob("*_config.json"))
        if tmpl_cfgs:
            found["scene_template_config"] = tmpl_cfgs[0]
    proto_p = ev_dir / f"{variant}_protocol.json" if variant else Path("/nonexistent_proto.json")
    if proto_p.is_file():
        found["protocol_json"] = proto_p
    exact_var_p = ev_dir / f"{variant}.json" if variant else Path("/nonexistent_var.json")
    if exact_var_p.is_file():
        found["variant_json"] = exact_var_p
    for p in (sorted(ev_dir.glob(f"{variant}_*")) if variant else []):
        if p.name.endswith("_states.npz"):
            found["states_npz"] = p
        elif p.name.endswith("_wave_e.json"):
            found["recording_window"] = p
        elif p.name.endswith("_control_trace.json"):
            found["control_trace"] = p
        elif p.name.endswith("_motion.csv"):
            found["motion_csv"] = p
        elif p.name.endswith("_motion.json"):
            found["motion_json"] = p
        elif p.name.endswith("_appearance.json"):
            found["appearance_json"] = p
        elif p.suffix == ".json" and not any(
            p.name.endswith(s)
            for s in ("_config.json", "_control_trace.json", "_protocol.json", "_summary.json", "_appearance.json", "_motion.json", "_trajectory.json", "_wave_e.json")
        ):
            found["variant_json"] = p
    spec_p = ev_dir / "physical_spec.json"
    if spec_p.is_file():
        found["spec_json"] = spec_p
        source = json.loads(spec_p.read_text(encoding="utf8"))
        selected = source.get("variants", {}).get(variant, {})
        for field, key, sha_field in (
            ("evidence_json", "variant_json", "evidence_json_sha256"),
            ("states_npz", "states_npz", "states_npz_sha256"),
        ):
            filename = selected.get(field)
            if filename and (ev_dir / filename).is_file():
                cand = ev_dir / filename
                digest = selected.get(sha_field)
                if digest and hashlib.sha256(cand.read_bytes()).hexdigest() != digest:
                    raise ValueError(f"{field} checksum differs from the physical specification")
                found[key] = cand
    return found

def _measured_contact_loads(selected, evidence):
    """Read the signed normal-load meter for each captured control interval."""
    name = selected.get("evidence_csv")
    if not name:
        return {}
    for key in ("spec_json","states_npz"):
        if key not in evidence:
            continue
        source = evidence[key].parent / name
        if not source.is_file():
            continue
        digest = selected.get("evidence_csv_sha256")
        if digest and hashlib.sha256(source.read_bytes()).hexdigest() != digest:
            raise ValueError("Contact CSV checksum differs from the physical specification")
        with source.open(encoding="utf-8-sig",newline="") as stream:
            rows = csv.DictReader(stream)
            if {"sample","impulse_n_s","loaded_duration_s","peak_force_n","interval_start_s"} <= set(rows.fieldnames or ()):
                return {int(r["sample"]):(float(r["impulse_n_s"]),float(r["loaded_duration_s"]),
                                          float(r["peak_force_n"]),float(r["interval_start_s"]),
                                          max(0.,-float(r.get("centre_gap_m") or 0)))
                        for r in rows if float(r["loaded_duration_s"]) > 0}
    return {}

def _resolve_verified_driver_path(canonical_root: Path, row: dict[str, Any]) -> Path:
    """Always prefer the verified 3D simulation driver (`canonical_root / driver_rel`), remaining 100% invariant under Gate 1B anonymization."""
    resolved: Path | None = None
    drv_rel = str(row.get("driver_rel") or "")
    if drv_rel:
        cand_rel = canonical_root / drv_rel
        if cand_rel.is_file():
            resolved = cand_rel
    if resolved is None:
        drv_p = Path(str(row["driver"]))
        drv_posix = drv_p.as_posix()
        if "/outputs/omnisense/canonical/drivers/" in drv_posix:
            cand_ver = canonical_root / "drivers" / drv_p.parent.name / drv_p.name
            if cand_ver.is_file():
                resolved = cand_ver
        if resolved is None:
            resolved = drv_p
    expected_sha = str(row.get("driver_sha256") or "").strip().lower()
    if expected_sha and resolved.is_file():
        actual_sha = hashlib.sha256(resolved.read_bytes()).hexdigest().lower()
        if actual_sha != expected_sha:
            raise ValueError(f"Driver SHA-256 mismatch for {resolved}: expected {expected_sha}, got {actual_sha}")
    return resolved

def _contact_mechanisms_root() -> Path | None:
    """Optional external benchmark data root configured via `SENSETWIN_SONIC_BENCH_ROOT`."""
    raw = os.environ.get("SENSETWIN_SONIC_BENCH_ROOT") or os.environ.get("SENSETWIN_CONTACT_MECHANISMS_ROOT")
    if not raw:
        return None
    p = Path(raw)
    return p if p.is_dir() else None

def _evidence_dir(explicit, env_var: str, *parts: str) -> Path | None:
    """Where an evidence directory comes from, most explicit first."""
    if explicit:
        return Path(explicit)
    if raw := os.environ.get(env_var):
        return Path(raw)
    base = _contact_mechanisms_root()
    return base.joinpath(*parts) if base is not None else None

def _default_asset_root(anchor: Path) -> Path | None:
    """Resolve an external asset root via `SENSETWIN_ASSET_ROOT` or an ancestor carrying `assets/models`."""
    raw = os.environ.get("SENSETWIN_ASSET_ROOT")
    if raw:
        p = Path(raw)
        if p.is_dir():
            return p
    for parent in (anchor, *anchor.parents):
        if (parent / "assets" / "models").is_dir():
            return parent
    repo_root = Path(__file__).resolve().parents[4]
    return repo_root if (repo_root / "assets").is_dir() else None
