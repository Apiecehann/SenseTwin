"""Frame the individual tabletop interactions within the shared ALOHA workcell."""
import numpy as np

from .aloha_workcell import ALOHA2_CAMERA_EYE, ALOHA2_CAMERA_LOOKAT


def square_camera(eye, target):
    # The bimanual harness applies episode extrinsics after selecting its fixed workcell pose.
    return dict(cam_eye_jitter=tuple(np.subtract(eye, ALOHA2_CAMERA_EYE)),
                cam_lookat_jitter=tuple(np.subtract(target, ALOHA2_CAMERA_LOOKAT)))
