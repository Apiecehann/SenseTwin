"""Single 224 square lab camera. Extrinsics use OpenGL, in metres."""

import numpy as np

EYE = (1.075, -0.270, 0.630)
LOOK = (0.400, 0.0, 0.140)
UP = (0.0, 0.0, 1.0)
FOV = 55.0
WRIST_FOV = 78.44138513493579


def look_at(eye, target, up):
    back = np.subtract(eye, target).astype(float)
    back /= np.linalg.norm(back)
    right = np.cross(up, back)
    right /= np.linalg.norm(right)
    T = np.eye(4)
    T[:3, :3] = np.column_stack([right, np.cross(back, right), back])
    T[:3, 3] = eye
    return T


def lab_pose():
    return look_at(EYE, LOOK, UP)
