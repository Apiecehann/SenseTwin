"""Explicit OpenGL pinhole calibration, table-plane check and deterministic fusion."""

import json
import numpy as np
from scipy.spatial.transform import Rotation

from sensetwin.sensors.geometry.geometry_3d import DEFAULT_WORKSPACE_BOUNDS

FLOW_CAMS = ("scene", "closeup")
CAMS = (("scene", "wrist"), ("scene", "wrist_left", "wrist_right"))


def pinhole(focal):
    if not np.isfinite(focal) or focal <= 0:
        raise ValueError("Expected a positive focal length")
    return np.array([[focal, 0.0, 111.5], [0.0, focal, 111.5], [0.0, 0.0, 1.0]])


def rays(K):
    K = np.asarray(K)
    if K.ndim != 3 or K.shape[1:] != (3, 3) or not np.isfinite(K).all() or (K[:, (0, 1), (0, 1)] <= 0).any():
        raise ValueError("Invalid camera intrinsics")
    y, x = np.mgrid[:224, :224]
    return np.stack(
        [np.stack(((x - k[0, 2]) / k[0, 0], (k[1, 2] - y) / k[1, 1], -np.ones_like(y)), -1) for k in K]
    ).astype("f")


def unproject_z_mm(depth, directions, transforms):
    camera = directions * depth[..., None].astype("f") * 0.001
    return np.einsum("vhwc,vdc->vhwd", camera, transforms[:, :3, :3]) + transforms[:, None, None, :3, 3]


def plane_check(depth, directions, transform):
    """Data on a table at world z=0 must support the declared *converted* Z convention."""
    valid = depth > 0
    if not valid.any():
        raise ValueError("Empty depth")
    delta = (directions[valid] @ transform[2, :3]) * depth[valid]
    axial = delta + transform[2, 3] * 1000.0
    radial = delta / np.linalg.norm(directions[valid], axis=1) + transform[2, 3] * 1000.0
    a, b = (float(np.mean(abs(v) <= 2.5)) for v in (axial, radial))
    if a < 0.03 or a <= b:
        raise ValueError(f"Depth/pose not confirmed by table plane: Z={a:.4f}, radial={b:.4f}")
    return dict(z=a, ray_distance=b)


def newton_rig(data, trace):
    names = data["cameras"].tolist()
    specs = json.loads(str(data["specs"]))
    K = []
    for name in names:
        lens = specs["depth:" + name]["lens"]
        if (
            lens != specs["camera:" + name]["lens"]
            or lens["mode"] != "perspective"
            or (lens["width"], lens["height"]) != (224, 224)
            or lens["principal_point"] is not None
            or any(any(v) for v in lens["distortion"].values())
        ):
            raise ValueError(f"Unsupported lens for {name}")
        K.append(pinhole(224 * lens["focal_length"] / lens["horizontal_aperture"]))
    pose, t = data["pose_xyzw"], data["timing"]
    if not np.allclose(t, trace["rgb_timing"], rtol=0, atol=1e-6) or not np.allclose(
        pose, trace["rgb_pose"], rtol=0, atol=1e-5
    ):
        raise ValueError("RGB/depth pose or timestamp mismatch")
    if not np.allclose(np.linalg.norm(pose[..., 3:], axis=-1), 1, rtol=0, atol=1e-4):
        raise ValueError("Invalid unit quaternion")
    T = np.broadcast_to(np.eye(4), (*pose.shape[:2], 4, 4)).copy()
    T[..., :3, :3] = (
        Rotation.from_quat(pose[..., 3:].reshape(-1, 4)).as_matrix().reshape(*pose.shape[:2], 3, 3)
    )
    T[..., :3, 3] = pose[..., :3]
    return np.stack(K), T.astype("f"), t


def require_lab(calibration, scene):
    from .rig import FOV, WRIST_FOV, lab_pose

    if len(calibration) not in (2, 3):
        raise ValueError("Unexpected camera count")
    angles = [FOV] + [WRIST_FOV] * (len(calibration) - 1)
    expected = np.stack([pinhole(112 / np.tan(np.deg2rad(f) / 2)) for f in angles])
    if not np.allclose(calibration, expected, atol=1.0e-3, rtol=0) or not np.allclose(
        scene, lab_pose(), atol=1.0e-5, rtol=0
    ):
        raise ValueError("Camera does not match common lab calibration")


def exposure_clock(data, t):
    rates = {
        "O02_coupled_fr3_parallel": 4000,
        "O05_coupled_piper_cell": 4000,
        "T02_coupled_fr3_parallel": 2000,
        "T03_coupled_fr3_parallel": 1200,
    }
    if data.get("source") == "O01_coupled_panda_driver":
        phase = 5 * np.arange(1, len(t) + 1) + 1
        return np.array_equal(t[:, 0, 2], phase / 150) and np.all(
            t[:, :, :2] == ((phase * 2000 // 150) / 2000)[:, None, None]
        )
    if data.get("source") in rates:
        hz = rates[data["source"]]
        i = np.arange(len(t))
        expected = (i * hz // 30) / hz
        return np.array_equal(t[:, 0, 2], i / 30) and np.all(t[:, :, :2] == expected[:, None, None])
    if data.get("source") in (
        "O01_verified_tool_replay",
        "A02_verified_bead_replay",
        "A02_coupled_panda_2f85",
    ):
        # This source is discretized at 2 kHz. Verify the last completed solve,
        # including the alternating 66/67-tick exposure intervals.
        i = np.arange(1, len(t) + 1)
        expected = (i * 2000 // 30) / 2000
        return np.array_equal(t[:, 0, 2], i / 30) and np.all(t[:, :, :2] == expected[:, None, None])
    return np.allclose(np.diff(t[:, :, 0], axis=0), 1 / 30, atol=1e-6, rtol=0)


def validate_rig(data, dual):
    process = data.get("source") == "A01_verified_jet_replay"
    expected = FLOW_CAMS if process else CAMS[int(dual)]
    n, v = len(data["state"]), len(expected)
    rgb, depth = data["rgb"], data["depth_mm"]
    if tuple(data["cameras"]) != expected or rgb.shape != (n, v, 224, 224, 3) or rgb.dtype != np.uint8:
        raise ValueError("Missing camera or RGB shape mismatch")
    if depth.shape != (n, v, 224, 224) or depth.dtype != np.uint16 or not (depth > 0).any(axis=(2, 3)).all():
        raise ValueError("Depth must be valid Z in millimetres per frame")
    if not np.array_equal(data["index"], np.arange(n)):
        raise ValueError("Non-consecutive control steps")
    t, T = data["timing"], data["T"]
    if (
        t.shape != (n, v, 4)
        or not np.isfinite(t).all()
        or not (t[:, :, 3] == 1).all()
        or (np.diff(t[:, :, :3], axis=-1) < -1e-7).any()
        or not np.allclose(t[:, :, :3], t[:, 0:1, :3], atol=1e-6, rtol=0)
        or not np.allclose(np.diff(t[:, :, 2], axis=0), 1 / 30, atol=1e-6, rtol=0)
        or not exposure_clock(data, t)
    ):
        raise ValueError("Causality or camera clock violation")
    if T.shape != (n, v, 4, 4) or not np.isfinite(T).all() or not np.allclose(T[..., 3, :], [0, 0, 0, 1]):
        raise ValueError("Invalid extrinsics")
    R = T[..., :3, :3]
    if (
        not np.allclose(R @ R.swapaxes(-2, -1), np.eye(3), atol=1e-5)
        or not np.allclose(np.linalg.det(R), 1, atol=1e-5)
        or not np.allclose(T[:, 0], T[0, 0], atol=1e-5)
    ):
        raise ValueError("Invalid rotation or unstable fixed camera")
    moving = np.ptp(T[:, 1:, :3, 3], axis=0).max(axis=1) >= 0.001
    if data.get("source") == "O05_coupled_piper_cell":
        # The support arm is actively driven about a constant target. Its
        # measured wrist is independently checked against both hand transforms.
        if (
            not dual
            or np.ptp(data["cell"]["reference"][:, :8], axis=0).any()
            or np.ptp(T[:, 1, :3, 3], axis=0).max() >= 1e-4
        ):
            raise ValueError("Unexpected O05 support motion")
        moving = moving[1:]
    elif data.get("fixed_support") == "O05_left":
        # The O05 fixture physically holds its left hand still during recovery.
        if (
            not dual
            or np.any(np.ptp(data["motor_controls"][:, 14:28], axis=0))
            or not np.allclose(T[:, 1], T[0, 1], rtol=0, atol=1.0e-6)
        ):
            raise ValueError("Unexpected support movement")
        moving = moving[1:]
    if process:
        if dual or not np.allclose(T[:, 1], T[0, 1], rtol=0, atol=1e-7):
            raise ValueError("A01 has a fixed inspection camera")
    if not process and not moving.all():
        raise ValueError("Static wrist pose during manipulation")
    require_lab(data["K"], T[:, 0])
    directions = rays(data["K"])
    checks = [plane_check(depth[i, 0], directions[0], T[i, 0]) for i in (0, n // 2, n - 1)]
    return directions, checks


def fuse(rgb, depth, T, directions, frame, count=2048):
    """Deterministic random sampling without replacement across valid multi-view pixels."""
    total = depth.size
    gen = np.random.default_rng([2026, frame])
    lo, hi = DEFAULT_WORKSPACE_BOUNDS
    # Process a random prefix; only expand to all pixels for heavily occluded workspaces.
    order = gen.permutation(total)
    for size in (min(total, count * 3), total):
        ids = order[:size]
        view = ids // (224 * 224)
        z = depth.ravel()[ids]
        xyz = directions.reshape(-1, 3)[ids] * (z[:, None].astype("f") * 0.001)
        world = np.einsum("nc,ndc->nd", xyz, T[view, :3, :3]) + T[view, :3, 3]
        valid = (z > 0) & (world >= lo).all(1) & (world <= hi).all(1)
        keep = np.flatnonzero(valid)[:count]
        if len(keep) == count:
            pixels = ids[keep]
            colors = rgb.reshape(-1, 3)[pixels].astype("f") / 255.0
            return np.column_stack((world[keep], colors)).astype("f"), pixels.astype("i4")
    raise ValueError(f"Insufficient observed workspace points at frame {frame}")
