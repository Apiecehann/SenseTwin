import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from sensetwin.envs.sim2real_bench.multimodal.arm_pilots import SEALED, verified_worker
from sensetwin.envs.sim2real_bench.multimodal.fr3_camera import wrist, check_depth
from sensetwin.envs.sim2real_bench.multimodal.rig import WRIST_FOV


def test_optical_center_outside_housing_and_rigid():
    center = np.array([0.0633736681193, 0.0, 0.0630071312189])
    axis = Rotation.from_euler("y", -20, degrees=True).as_matrix()[:, 2]
    H = wrist(np.zeros(3), np.eye(3))
    np.testing.assert_allclose(H[:3, 3] - center, axis * 0.0125, atol=1e-8)
    np.testing.assert_allclose(H[:3, 2], -axis, atol=1e-8)
    np.testing.assert_allclose(H[:3, :3].T @ H[:3, :3], np.eye(3), atol=1e-12)
    # The target lies inside the image at the nominal jaw centre.
    v = H[:3, :3].T @ ([0, 0, 0.148] - H[:3, 3])
    assert v[2] < 0 and max(abs(v[:2])) < -v[2] * np.tan(np.deg2rad(WRIST_FOV / 2))
    T = np.eye(4)
    T[:3, :3] = Rotation.from_euler("xyz", [45, 23, -27], degrees=True).as_matrix()
    T[:3, 3] = [0.1, 0.2, 0.3]
    np.testing.assert_allclose(wrist(T[:3, 3], T[:3, :3]), T @ H, atol=1e-12)


def test_full_raster_near_field_guard():
    image = np.full((2, 224, 224), 80, dtype=np.uint16)
    check_depth(image)
    image[1, 98, 100] = 14
    with pytest.raises(ValueError, match="obstruction"):
        check_depth(image)


@pytest.mark.parametrize("pilot", list(SEALED))
def test_only_exact_captured_pair_can_be_reprojected(pilot):
    worker, metrics, raw = SEALED[pilot]
    rec = dict(case=0, arm_pilot=pilot, metrics_sha256=metrics, trajectory_sha256=raw)
    assert verified_worker(rec, worker, "current")
    for field, val in dict(
        case=1, arm_pilot="another", metrics_sha256="changed", trajectory_sha256="changed"
    ).items():
        assert not verified_worker(dict(rec, **{field: val}), worker, "current")
    assert not verified_worker(rec, "changed", "current")
