"""Rigid virtual optical centre anchored to the FR3 D405 housing mesh in the locked MJCF."""

import numpy as np

MOUNT = "fr3_d405_face_v1"
HOUSING = "g12_D405HousingCollider"
CENTRE = np.array([0.0633736681193, 0.0, 0.0630071312189])
# Local +X is the thin axis of mesh12. The front face is 11.5 mm from its centre.
AXIS = np.array([-0.342020123, 0.0, 0.939692628])
AXIS /= np.linalg.norm(AXIS)
OFFSET = CENTRE + 0.0125 * AXIS


def wrist(p, R):
    """OpenGL pose. Keep the image upright relative to flange +X."""
    if __package__:
        from .rig import look_at
    else:
        from rig import look_at
    eye = p + R @ OFFSET
    return look_at(eye, eye + R @ AXIS, R[:, 0])


def verify_housing(m, mj):
    housing = m.geom(HOUSING)
    rotation = np.empty(9)
    mj.mju_quat2Mat(rotation, housing.quat)
    if (
        m.body(housing.bodyid[0]).name != "base"
        or not np.allclose(housing.pos, CENTRE, atol=1e-8, rtol=0)
        or not np.allclose(rotation.reshape(3, 3)[:, 0], AXIS, atol=1e-8, rtol=0)
        or abs(housing.size[0] - 0.0115) > 1e-7
    ):
        raise ValueError("Unexpected FR3 housing pose or lens axis")


def check_depth(depth):
    # The three audited cases have no object within 30 mm of the lens. Check
    # the complete raster, not just the centre pixel or sampled point cloud.
    if (
        depth.ndim != 3
        or depth.shape[1:] != (224, 224)
        or not len(depth)
        or np.any((depth > 0) & (depth < 30))
    ):
        raise ValueError("Near-field obstruction in FR3 wrist camera")
