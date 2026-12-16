"""Verification of recorded T01 and native T04/T05 flange-mounted cameras."""

import numpy as np
from .fr3_camera import MOUNT, wrist
from .rig import lab_pose
from .geometry import CAMS

CODES = ("T01", "T04", "T05")


def check(hand, T, depth):
    n = len(depth)
    if (
        hand.shape != (n, 3, 4)
        or T.shape != (n, 2, 4, 4)
        or depth.shape != (n, 224, 224)
        or not n
        or not np.isfinite(hand).all()
        or not np.allclose(T[:, 0], lab_pose(), atol=1e-6, rtol=0)
    ):
        raise ValueError("Invalid native FR3 wrist capture")
    R = hand[:, :, :3]
    if not np.allclose(R.transpose(0, 2, 1) @ R, np.eye(3), rtol=0, atol=1e-8) or np.any(
        np.linalg.det(R) < 0
    ):
        raise ValueError("Invalid native FR3 hand rotation")
    expected = np.asarray([wrist(h[:, 3], h[:, :3]) for h in hand])
    if not np.allclose(T[:, 1], expected, atol=1e-6, rtol=0):
        raise ValueError("Native FR3 wrist detached from its flange")
    if ((depth > 0) & (depth < 30)).all(axis=0).any():
        raise ValueError("Persistent near-field FR3 obstruction")


def attach(data):
    check(data["flange"], data["T"], data["depth_mm"][:, 1])
    data["render"].update(wrist_mount=MOUNT)


def verify(ep, render):
    if render.get("wrist_mount") != MOUNT:
        raise ValueError("Expected housing-mounted FR3 wrist")
    s = ep["observation.sensors"]
    T = np.stack([s["depth:" + cam + "/camera_to_world_m"][:] for cam in CAMS[0]], axis=1)
    check(ep["native/flange"][:], T, s["depth:wrist/values"][:])
