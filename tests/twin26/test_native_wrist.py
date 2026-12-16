import h5py
import numpy as np
import pytest

from scripts.reproject_twin26 import compare
from sensetwin.envs.sim2real_bench.multimodal.fr3_camera import wrist
from sensetwin.envs.sim2real_bench.multimodal.native_wrist import check
from sensetwin.envs.sim2real_bench.multimodal.rig import lab_pose


def test_hand_camera_agrees_before_and_after_motion():
    hand = np.repeat(np.eye(4)[None, :3], 2, axis=0)
    hand[1, 0, 3] = 0.1
    cams = np.asarray([[lab_pose(), wrist(h[:, 3], h[:, :3])] for h in hand])
    depth = np.full((2, 224, 224), 60, dtype=np.uint16)
    depth[1, 105:108] = 21
    check(hand, cams, depth)
    with pytest.raises(ValueError, match="detached"):
        check(hand, cams[::-1], depth)
    depth[0, 105:108] = 21
    with pytest.raises(ValueError, match="obstruction"):
        check(hand, cams, depth)
    hand[0, :, 2] *= -1
    with pytest.raises(ValueError, match="rotation"):
        check(hand, cams, depth)


def test_wrist_change_leaves_primary_rgbd_and_telemetry_intact(tmp_path):
    old, new = tmp_path / "a.h5", tmp_path / "b.h5"
    for i, p in enumerate([old, new]):
        with h5py.File(p, "w") as f:
            g = f.create_group("episode_0000")
            for k in (
                "action",
                "timestamp",
                "observation.state",
                "native/command",
                "native/contact_rows",
                "observation.images.scene",
                "observation.sensors/depth:scene/values",
                "observation.sensors/depth:wrist/K",
            ):
                g[k] = [0]
            g["observation.images.wrist"] = [i]
            g["observation.sensors/depth:wrist/camera_to_world_m"] = [i]
    keys = compare(old, new, wrist_only=True)
    assert len(keys) == 8
    with pytest.raises(ValueError, match="outside"):
        compare(old, new)
    for key in keys:
        with h5py.File(new, "r+") as f:
            f["episode_0000/" + key][0] = 2
        with pytest.raises(ValueError, match="outside"):
            compare(old, new, wrist_only=True)
        with h5py.File(new, "r+") as f:
            f["episode_0000/" + key][0] = 0
