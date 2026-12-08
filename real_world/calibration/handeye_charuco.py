"""ChArUco hand-eye calibration (`eye-to-hand` & `eye-in-hand`) and dual-camera reprojection verification.

Clean, zero-hardcoded-path distillation of the Fudan Franka ChArUco calibration suite:
- Compatible with both OpenCV >= 4.7 (`cv2.aruco.CharucoDetector`) and legacy `cv2.aruco` APIs
- Rejects degenerate / single-axis pose sets before calling `cv2.calibrateHandEye`
- Validates `SO(3)` orthonormality, physical translation range, and residual thresholds
- Distinguishes flange-mounted (`T_cam2flange`) vs TCP-mounted (`T_cam2ee`) wrist cameras
- Cross-checks fixed (`scene`) vs wrist (`eye-in-hand`) extrinsics with optional `F_T_EE` & lens distortion
"""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any
import numpy as np

from real_world.aligner import normalize_handeye_transform
from real_world.rotation import matrix_to_rotvec

DEFAULT_SQUARES_X = 7
DEFAULT_SQUARES_Y = 5
DEFAULT_SQUARE_LEN_M = 0.0251
DEFAULT_MARKER_RATIO = 0.6


@dataclass(frozen=True, slots=True)
class HandEyeSolution:
    """Solved `4x4` hand-eye transform in meters along with rigid-body consistency residuals."""

    mode: str                     # "fixed" (T_cam2base) | "wrist" (T_cam2flange / T_cam2ee)
    method: str                   # "TSAI" | "PARK" | "HORAUD" | "ANDREFF"
    transform_m: np.ndarray       # (4, 4) float64 in meters
    median_trans_mm: float
    median_rot_deg: float
    residuals_t_mm: tuple[float, ...]
    residuals_rot_deg: tuple[float, ...]
    num_poses: int
    parent_frame: str = "base"    # "base" | "flange" | "ee"


def make_charuco_board(
    *,
    squares_x: int = DEFAULT_SQUARES_X,
    squares_y: int = DEFAULT_SQUARES_Y,
    square_len_m: float = DEFAULT_SQUARE_LEN_M,
    marker_ratio: float = DEFAULT_MARKER_RATIO,
    dict_id: int | None = None,
) -> Any:
    """Create the `7x5` (`25.1 mm`, `DICT_6X6_1000`) ChArUco board used on the Franka cell."""
    import cv2

    aruco_dict = cv2.aruco.getPredefinedDictionary(
        cv2.aruco.DICT_6X6_1000 if dict_id is None else int(dict_id)
    )
    return cv2.aruco.CharucoBoard(
        (int(squares_x), int(squares_y)),
        float(square_len_m),
        float(square_len_m) * float(marker_ratio),
        aruco_dict,
    )


def detect_charuco_pose(
    image_rgb_or_bgr: np.ndarray,
    intrinsics_k: np.ndarray,
    dist_coeffs: np.ndarray | None = None,
    *,
    board: Any = None,
    min_corners: int = 6,
) -> tuple[np.ndarray | None, int, dict[int, tuple[np.ndarray, np.ndarray]]]:
    """Detect ChArUco corners and solve `T_target_to_cam` (`4x4` meters).

    Returns `(T_target2cam_m_or_None, num_corners, corner_id_to_(obj_pt_m, img_uv_px))`.
    """
    import cv2

    if board is None:
        board = make_charuco_board()
    k = np.asarray(intrinsics_k, dtype=np.float64).reshape(3, 3)
    dist = np.zeros(5, dtype=np.float64) if dist_coeffs is None else np.asarray(dist_coeffs, dtype=np.float64)
    gray = (
        cv2.cvtColor(image_rgb_or_bgr, cv2.COLOR_RGB2GRAY)
        if image_rgb_or_bgr.ndim == 3
        else np.asarray(image_rgb_or_bgr)
    )

    corner_map: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    if hasattr(cv2.aruco, "CharucoDetector"):
        detector = cv2.aruco.CharucoDetector(board)
        cc, ci, _mc, _mi = detector.detectBoard(gray)
        if ci is None or len(ci) < min_corners:
            return None, (0 if ci is None else int(len(ci))), corner_map
        objp, imgp = board.matchImagePoints(cc, ci, None, None)
        if objp is None or len(objp) < min_corners:
            return None, int(len(ci)), corner_map
        obj_arr = np.asarray(objp, dtype=np.float32).reshape(-1, 3)
        img_arr = np.asarray(imgp, dtype=np.float32).reshape(-1, 2)
        for cid, o_pt, u_pt in zip(ci.ravel(), obj_arr, img_arr):
            corner_map[int(cid)] = (o_pt.astype(np.float64), u_pt.astype(np.float64))
        ok, rvec, tvec = cv2.solvePnP(obj_arr, img_arr, k, dist, flags=cv2.SOLVEPNP_ITERATIVE)
        if not ok:
            return None, int(len(ci)), corner_map
        count = int(len(ci))
    else:
        aruco_dict = board.getDictionary()
        corners, ids, _ = cv2.aruco.detectMarkers(gray, aruco_dict)
        if ids is None or len(ids) < 4:
            return None, 0, corner_map
        ok, cc, ci = cv2.aruco.interpolateCornersCharuco(corners, ids, gray, board)
        if not ok or ci is None or len(ci) < min_corners:
            return None, 0, corner_map
        chess_corners = np.asarray(board.getChessboardCorners(), dtype=np.float64)
        for cid, u_pt in zip(ci.ravel(), np.asarray(cc, dtype=np.float64).reshape(-1, 2)):
            corner_map[int(cid)] = (chess_corners[int(cid)], u_pt)
        obj_arr = np.stack([corner_map[int(cid)][0] for cid in ci.ravel()]).astype(np.float32)
        img_arr = np.asarray(cc, dtype=np.float32).reshape(-1, 2)
        ok, rvec, tvec = cv2.solvePnP(obj_arr, img_arr, k, dist, flags=cv2.SOLVEPNP_ITERATIVE)
        if not ok:
            return None, int(len(ci)), corner_map
        count = int(len(ci))

    tf = np.eye(4, dtype=np.float64)
    tf[:3, :3] = cv2.Rodrigues(rvec)[0]
    tf[:3, 3] = np.asarray(tvec, dtype=np.float64).ravel()
    return tf, count, corner_map


def compute_handeye_residuals(
    mode: str,
    transform_m: np.ndarray,
    ee_to_base_poses_m: list[np.ndarray],
    target_to_cam_poses_m: list[np.ndarray],
) -> tuple[list[float], list[float], float, float]:
    """Evaluate per-pose rigid-body invariance residuals `(t_mm_list, rot_deg_list, med_t_mm, med_rot_deg)`."""
    if mode not in ("fixed", "wrist"):
        raise ValueError(f"mode must be 'fixed' or 'wrist'; got {mode!r}")
    x_mat = np.asarray(transform_m, dtype=np.float64).reshape(4, 4)
    invariants = []
    for fk, b_mat in zip(ee_to_base_poses_m, target_to_cam_poses_m, strict=True):
        a_fk = np.asarray(fk, dtype=np.float64).reshape(4, 4)
        b_tc = np.asarray(b_mat, dtype=np.float64).reshape(4, 4)
        if mode == "wrist":
            invariants.append(a_fk @ x_mat @ b_tc)
        else:
            invariants.append(np.linalg.inv(a_fk) @ x_mat @ b_tc)
    ps = np.stack(invariants, axis=0)
    trans = ps[:, :3, 3]
    t_med = np.median(trans, axis=0)
    dt_mm = np.linalg.norm(trans - t_med, axis=1) * 1000.0
    ref_idx = int(np.argmin(dt_mm))
    r_ref = ps[ref_idx, :3, :3]
    angles_deg = [
        float(np.degrees(np.linalg.norm(matrix_to_rotvec(r_ref.T @ p[:3, :3]))))
        for p in ps
    ]
    t_list = [round(float(v), 3) for v in dt_mm]
    a_list = [round(float(v), 4) for v in angles_deg]
    return t_list, a_list, float(np.median(dt_mm)), float(np.median(angles_deg))


def _check_rotational_excitation(poses: list[np.ndarray], label: str, min_second_axis_deg: float) -> None:
    """Require rotations around at least 2 linearly independent axes (`sigma_2 >= min_second_axis_deg`)."""
    r0 = poses[0][:3, :3]
    rotvecs = np.stack(
        [matrix_to_rotvec(r0.T @ p[:3, :3]).astype(np.float64) for p in poses[1:]],
        axis=0,
    )
    if not np.all(np.isfinite(rotvecs)):
        raise ValueError(f"Non-finite rotation matrix in {label} poses")
    _, svals, _ = np.linalg.svd(rotvecs, full_matrices=False)
    second_deg = float(np.degrees(svals[1])) if len(svals) >= 2 else 0.0
    if second_deg < float(min_second_axis_deg):
        raise ValueError(
            f"Degenerate {label} poses for hand-eye calibration: second rotational singular value "
            f"is {second_deg:.2f} deg (< {min_second_axis_deg:.2f} deg); collect multi-axis tilts"
        )


def _is_valid_rigid_solution(
    x_mat: np.ndarray,
    *,
    min_translation_m: float = 0.005,
    max_translation_m: float = 3.0,
) -> bool:
    if not np.all(np.isfinite(x_mat)):
        return False
    rot = x_mat[:3, :3]
    det = float(np.linalg.det(rot))
    ortho_err = float(np.linalg.norm(rot.T @ rot - np.eye(3)))
    t_norm = float(np.linalg.norm(x_mat[:3, 3]))
    return (
        abs(det - 1.0) <= 1e-2
        and ortho_err <= 1e-2
        and float(min_translation_m) <= t_norm <= float(max_translation_m)
    )


def _solve_park_martin_numpy(a_mats: list[np.ndarray], b_mats: list[np.ndarray]) -> np.ndarray | None:
    """Closed-form SE(3) Park & Martin (1994) solver for `(A_j^-1 A_i) X = X (B_j B_i^-1)` in pure NumPy."""
    h_mat = np.zeros((3, 3), dtype=np.float64)
    c_blocks: list[np.ndarray] = []
    d_blocks: list[np.ndarray] = []
    pairs: list[tuple[np.ndarray, np.ndarray]] = []
    n = len(a_mats)
    for j in range(n):
        a_j_inv = np.linalg.inv(a_mats[j])
        for i in range(j + 1, n):
            a_rel = a_j_inv @ a_mats[i]
            b_rel = b_mats[j] @ np.linalg.inv(b_mats[i])
            alpha = matrix_to_rotvec(a_rel[:3, :3]).astype(np.float64)
            beta = matrix_to_rotvec(b_rel[:3, :3]).astype(np.float64)
            if float(np.linalg.norm(alpha)) < 1e-4 or float(np.linalg.norm(beta)) < 1e-4:
                continue
            h_mat += np.outer(alpha, beta)
            pairs.append((a_rel, b_rel))
    if len(pairs) < 3:
        return None
    u_mat, _, vt_mat = np.linalg.svd(h_mat)
    sign = 1.0 if float(np.linalg.det(u_mat @ vt_mat)) >= 0.0 else -1.0
    r_x = u_mat @ np.diag([1.0, 1.0, sign]) @ vt_mat
    eye3 = np.eye(3, dtype=np.float64)
    for a_rel, b_rel in pairs:
        c_blocks.append(a_rel[:3, :3] - eye3)
        d_blocks.append(r_x @ b_rel[:3, 3] - a_rel[:3, 3])
    t_x, _, rank, _ = np.linalg.lstsq(np.vstack(c_blocks), np.concatenate(d_blocks), rcond=None)
    if int(rank) < 3:
        return None
    out = np.eye(4, dtype=np.float64)
    out[:3, :3] = r_x
    out[:3, 3] = t_x
    return out


def solve_handeye(
    mode: str,
    ee_to_base_poses_m: list[np.ndarray],
    target_to_cam_poses_m: list[np.ndarray],
    *,
    drop_indices: set[int] | None = None,
    wrist_parent_frame: str = "flange",
    min_excitation_deg: float = 5.0,
    max_median_trans_mm: float = 30.0,
    max_median_rot_deg: float = 5.0,
) -> HandEyeSolution:
    """Solve `T_cam2base` (`mode='fixed'`) or `T_cam2flange`/`T_cam2ee` (`mode='wrist'`) in meters."""
    if mode not in ("fixed", "wrist"):
        raise ValueError(f"mode must be 'fixed' or 'wrist'; got {mode!r}")
    if wrist_parent_frame not in ("flange", "ee"):
        raise ValueError(f"wrist_parent_frame must be 'flange' or 'ee'; got {wrist_parent_frame!r}")
    drops = drop_indices or set()
    fks = [np.asarray(p, dtype=np.float64).reshape(4, 4) for i, p in enumerate(ee_to_base_poses_m) if i not in drops]
    tcs = [np.asarray(p, dtype=np.float64).reshape(4, 4) for i, p in enumerate(target_to_cam_poses_m) if i not in drops]
    if len(fks) != len(tcs) or len(fks) < 4:
        raise ValueError(f"Need at least 4 paired poses for hand-eye calibration; got {len(fks)}")

    _check_rotational_excitation(fks, "robot", min_excitation_deg)
    _check_rotational_excitation(tcs, "camera_target", min_excitation_deg)

    a_mats = [fk if mode == "wrist" else np.linalg.inv(fk) for fk in fks]
    candidates: list[tuple[str, np.ndarray]] = []
    try:
        import cv2

        methods = {
            "TSAI": cv2.CALIB_HAND_EYE_TSAI,
            "PARK": cv2.CALIB_HAND_EYE_PARK,
            "HORAUD": cv2.CALIB_HAND_EYE_HORAUD,
            "ANDREFF": cv2.CALIB_HAND_EYE_ANDREFF,
        }
        for name, flag in methods.items():
            try:
                r_x, t_x = cv2.calibrateHandEye(
                    [m[:3, :3] for m in a_mats],
                    [m[:3, 3] for m in a_mats],
                    [m[:3, :3] for m in tcs],
                    [m[:3, 3] for m in tcs],
                    method=flag,
                )
                x_mat = np.eye(4, dtype=np.float64)
                x_mat[:3, :3] = r_x
                x_mat[:3, 3] = np.asarray(t_x, dtype=np.float64).ravel()
                candidates.append((name, x_mat))
            except Exception:
                continue
    except ImportError:
        pass

    park_np = _solve_park_martin_numpy(a_mats, tcs)
    if park_np is not None:
        candidates.append(("PARK" if not candidates else "PARK_SE3", park_np))

    parent_frame = wrist_parent_frame if mode == "wrist" else "base"
    best_score: float | None = None
    best_sol: HandEyeSolution | None = None

    for name, x_mat in candidates:
        if not _is_valid_rigid_solution(x_mat):
            continue
        t_list, a_list, med_t, med_a = compute_handeye_residuals(mode, x_mat, fks, tcs)
        if med_t > float(max_median_trans_mm) or med_a > float(max_median_rot_deg):
            continue
        score = med_t + 10.0 * med_a
        if best_score is None or score < best_score:
            best_score = score
            best_sol = HandEyeSolution(
                mode=mode,
                method=name,
                transform_m=x_mat,
                median_trans_mm=med_t,
                median_rot_deg=med_a,
                residuals_t_mm=tuple(t_list),
                residuals_rot_deg=tuple(a_list),
                num_poses=len(fks),
                parent_frame=parent_frame,
            )

    if best_sol is None:
        raise RuntimeError(
            f"No calibrateHandEye candidate satisfied rigid-body and residual gates "
            f"(med_t <= {max_median_trans_mm} mm, med_rot <= {max_median_rot_deg} deg) for mode={mode!r}"
        )
    return best_sol


def save_handeye_solution(
    out_dir: str | Path,
    solution: HandEyeSolution,
    *,
    npy_unit: str = "m",
    calibrated_in_rotated_frame: bool = True,
) -> tuple[Path, Path]:
    """Write `hand_eye_{mode}.npy` and `handeye_report_{mode}.json` (`X_m` always in meters)."""
    if npy_unit not in ("m", "mm"):
        raise ValueError(f"npy_unit must be 'm' or 'mm'; got {npy_unit!r}")
    target_dir = Path(out_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    mat_out = solution.transform_m.copy()
    if npy_unit == "mm":
        mat_out[:3, 3] *= 1000.0
    npy_path = target_dir / f"hand_eye_{solution.mode}.npy"
    json_path = target_dir / f"handeye_report_{solution.mode}.json"
    np.save(npy_path, mat_out)
    if solution.mode == "wrist":
        kind = "T_cam2flange" if solution.parent_frame == "flange" else "T_cam2ee"
    else:
        kind = "T_cam2base"
    report = {
        "method": solution.method,
        "kind": kind,
        "parent_frame": solution.parent_frame,
        "npy_unit": npy_unit,
        "calibrated_in_rotated_frame": bool(calibrated_in_rotated_frame),
        "n_poses": solution.num_poses,
        "X_m": solution.transform_m.tolist(),
        "residuals": {
            "t_mm": list(solution.residuals_t_mm),
            "ang_deg": list(solution.residuals_rot_deg),
            "med_t": solution.median_trans_mm,
            "med_ang": solution.median_rot_deg,
        },
    }
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return npy_path, json_path


def cross_check_reprojection(
    *,
    ee_to_base_m: np.ndarray,
    scene_T_base: np.ndarray,
    wrist_T_ee: np.ndarray,
    scene_k: np.ndarray,
    wrist_T_board_m: np.ndarray,
    common_corners: dict[int, tuple[np.ndarray, np.ndarray]],
    wrist_parent_frame: str = "ee",
    flange_to_base_m: np.ndarray | None = None,
    flange_to_ee_m: np.ndarray | None = None,
    scene_dist_coeffs: np.ndarray | None = None,
    scene_unit: str = "auto",
    wrist_unit: str = "auto",
) -> dict[str, Any]:
    """Project ChArUco 3D corners seen in the wrist camera into the fixed scene camera and measure pixel error.

    Supports both TCP-mounted (`wrist_parent_frame='ee'`) and flange-mounted (`wrist_parent_frame='flange'`,
    using `flange_to_base_m` or `ee_to_base_m @ inv(flange_to_ee_m)`) wrist calibrations, as well as
    non-zero `scene_dist_coeffs` via `cv2.projectPoints`.
    """
    t_ee2base = np.asarray(ee_to_base_m, dtype=np.float64).reshape(4, 4)
    if wrist_parent_frame == "flange":
        if flange_to_base_m is not None:
            t_parent2base = np.asarray(flange_to_base_m, dtype=np.float64).reshape(4, 4)
        elif flange_to_ee_m is not None:
            t_parent2base = t_ee2base @ np.linalg.inv(np.asarray(flange_to_ee_m, dtype=np.float64).reshape(4, 4))
        else:
            t_parent2base = t_ee2base
    else:
        t_parent2base = t_ee2base

    t_scene2base = normalize_handeye_transform(scene_T_base, unit=scene_unit).astype(np.float64)
    t_wrist2parent = normalize_handeye_transform(wrist_T_ee, unit=wrist_unit).astype(np.float64)
    t_board2wrist = np.asarray(wrist_T_board_m, dtype=np.float64).reshape(4, 4)
    k_scene = np.asarray(scene_k, dtype=np.float64).reshape(3, 3)

    t_base2scene = np.linalg.inv(t_scene2base)
    t_board2scene = t_base2scene @ t_parent2base @ t_wrist2parent @ t_board2wrist

    use_cv_dist = scene_dist_coeffs is not None and bool(
        np.any(np.abs(np.asarray(scene_dist_coeffs, dtype=np.float64)) > 0.0)
    )
    cv2_mod: Any = None
    if use_cv_dist:
        import cv2 as cv2_mod

    errors_px: list[float] = []
    for _cid, (obj_xyz_m, scene_uv) in sorted(common_corners.items()):
        pt_board = np.array([obj_xyz_m[0], obj_xyz_m[1], obj_xyz_m[2], 1.0], dtype=np.float64)
        pt_scene = t_board2scene @ pt_board
        if pt_scene[2] <= 1e-6:
            continue
        if use_cv_dist and cv2_mod is not None:
            proj, _ = cv2_mod.projectPoints(
                pt_scene[:3].reshape(1, 1, 3),
                np.zeros((3, 1), dtype=np.float64),
                np.zeros((3, 1), dtype=np.float64),
                k_scene,
                np.asarray(scene_dist_coeffs, dtype=np.float64),
            )
            proj_uv = proj.reshape(2)
        else:
            proj_uv = (k_scene @ (pt_scene[:3] / pt_scene[2]))[:2]
        errors_px.append(float(np.linalg.norm(proj_uv - np.asarray(scene_uv, dtype=np.float64))))

    if not errors_px:
        return {"num_corners": 0, "status": "no_valid_projections"}
    arr = np.asarray(errors_px, dtype=np.float64)
    med = float(np.median(arr))
    status = "consistent" if med < 8.0 else ("marginal" if med < 30.0 else "inconsistent")
    return {
        "num_corners": int(len(arr)),
        "median_px": round(med, 2),
        "mean_px": round(float(arr.mean()), 2),
        "max_px": round(float(arr.max()), 2),
        "status": status,
    }
