"""CLI entry point for ChArUco hand-eye calibration (`solve`) and dual-view sanity verification."""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_ROOT = str(_Path(__file__).resolve().parents[1])
if _ROOT not in _sys.path:
    _sys.path.insert(0, _ROOT)

import argparse
import json
from pathlib import Path
import sys
import numpy as np

from real_world.calibration.handeye_charuco import save_handeye_solution, solve_handeye


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="scripts/calibrate_handeye.py",
        description="Solve eye-to-hand (`fixed`) or eye-in-hand (`wrist`) ChArUco calibration from paired poses.",
    )
    ap.add_argument("--mode", choices=("fixed", "wrist"), required=True, help="Camera mounting mode")
    ap.add_argument(
        "--poses-json",
        type=Path,
        required=True,
        help="JSON list of `{T_gripper2base_m: 4x4, T_target2cam_m: 4x4}` records",
    )
    ap.add_argument("--out-dir", type=Path, required=True, help="Output directory for `.npy` and report `.json`")
    ap.add_argument(
        "--wrist-frame",
        choices=("flange", "ee"),
        default="flange",
        help="Parent frame represented by `T_gripper2base_m` in `--mode wrist` (`flange` = `O_T_F`, `ee` = `O_T_EE`)",
    )
    ap.add_argument(
        "--npy-unit",
        choices=("m", "mm"),
        default="m",
        help="Translation unit written to `hand_eye_<mode>.npy` (`X_m` in JSON is always meters)",
    )
    ap.add_argument(
        "--unrotated-calibration",
        action="store_true",
        help="Mark report `calibrated_in_rotated_frame=false` when solved on raw unrotated sensor images",
    )
    ap.add_argument("--max-med-trans-mm", type=float, default=30.0, help="Maximum accepted median translation residual [mm]")
    ap.add_argument("--max-med-rot-deg", type=float, default=5.0, help="Maximum accepted median rotation residual [deg]")
    ap.add_argument("--drop", type=str, default="", help="Comma-separated outlier pose indices to exclude")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    records = json.loads(args.poses_json.read_text(encoding="utf-8"))
    if not isinstance(records, list):
        print("[calibrate_handeye] --poses-json must contain a JSON array", file=sys.stderr)
        return 2
    drops = {int(tok) for tok in args.drop.split(",") if tok.strip()}
    fks = [np.asarray(item["T_gripper2base_m"], dtype=np.float64) for item in records]
    tcs = [np.asarray(item["T_target2cam_m"], dtype=np.float64) for item in records]
    try:
        sol = solve_handeye(
            args.mode,
            fks,
            tcs,
            drop_indices=drops,
            wrist_parent_frame=args.wrist_frame,
            max_median_trans_mm=args.max_med_trans_mm,
            max_median_rot_deg=args.max_med_rot_deg,
        )
    except (ValueError, RuntimeError) as exc:
        print(f"[calibrate_handeye] REJECTED: {exc}", file=sys.stderr)
        return 2

    npy_path, json_path = save_handeye_solution(
        args.out_dir,
        sol,
        npy_unit=args.npy_unit,
        calibrated_in_rotated_frame=not bool(args.unrotated_calibration),
    )
    print(
        f"[calibrate_handeye] OK | mode={sol.mode} ({sol.parent_frame}) | method={sol.method} | "
        f"poses={sol.num_poses} | med_t={sol.median_trans_mm:.2f}mm | "
        f"med_rot={sol.median_rot_deg:.3f}deg | saved={npy_path} & {json_path}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
