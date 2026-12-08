"""Hand-eye calibration and multi-view extrinsic cross-verification utilities."""
from real_world.calibration.handeye_charuco import (
    HandEyeSolution,
    compute_handeye_residuals,
    cross_check_reprojection,
    detect_charuco_pose,
    make_charuco_board,
    save_handeye_solution,
    solve_handeye,
)

__all__ = [
    "HandEyeSolution",
    "compute_handeye_residuals",
    "cross_check_reprojection",
    "detect_charuco_pose",
    "make_charuco_board",
    "save_handeye_solution",
    "solve_handeye",
]
