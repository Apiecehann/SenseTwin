"""Geometric checks on the common felt surface and camera sample location."""

import numpy as np
import pytest

from sensetwin.envs.sim2real_bench.multimodal import studio
from sensetwin.envs.sim2real_bench.multimodal.rig import FOV, WRIST_FOV, lab_pose
from sensetwin.envs.sim2real_bench.multimodal.geometry import pinhole, rays, unproject_z_mm


@pytest.mark.parametrize("angle", [FOV, WRIST_FOV])
def test_pixel_centre_matches_backprojection(angle):
    k = pinhole(112 / np.tan(np.deg2rad(angle) / 2))
    np.testing.assert_allclose(studio.directions(angle), rays(k[None])[0], atol=1.0e-7)


def test_depth_test_never_paints_foreground(monkeypatch):
    def view(*args):
        return np.full((224, 224, 3), 200, dtype=np.uint8), np.full((224, 224), 0.7, dtype="f")

    monkeypatch.setattr(studio, "fixed", view)
    image = np.ones((224, 224, 3), dtype=np.uint8)
    z = np.ones((224, 224), dtype="f")
    z[:112] = 0.4
    result = studio.compose(image, z, lab_pose(), FOV, 0.01, 3.0)
    assert np.all(result[:112] == z[:112]) and np.all(image[:112] == 1)
    assert np.all(result[112:] == np.float32(0.7)) and np.all(image[112:] == 200)


@pytest.mark.skipif(not studio.MESH.is_file(), reason="requires the pinned Newton lab asset")
def test_lab_surface_respects_world_units():
    pose = lab_pose()
    rgb, z = studio.bench(pose, FOV, studio.surface())
    valid = np.isfinite(z)
    assert np.mean(valid) > 0.4 and rgb[valid].std() > 2
    dirs = studio.directions(FOV)
    xyz = unproject_z_mm(np.rint(np.where(valid, z, 0) * 1000)[None], dirs[None], pose[None])[0]
    # Felt relief is always in [-0.30, 0] mm. Millimetre rounding adds <=0.5 mm.
    assert np.max(xyz[valid, 2]) < 0.00051 and np.min(xyz[valid, 2]) > -0.00081
    assert abs(np.median(xyz[valid, 2]) + 0.00015) < 0.0001


def test_lab_asset_digest_required(tmp_path, monkeypatch):
    from importlib.util import find_spec

    if find_spec("cv2") is None:
        pytest.skip("requires OpenCV")
    p = tmp_path / "wrong.npz"
    p.write_bytes(b"not a studio mesh")
    monkeypatch.setattr(studio, "MESH", p)
    studio.surface.cache_clear()
    with pytest.raises(ValueError, match="Unverified studio"):
        studio.surface()
