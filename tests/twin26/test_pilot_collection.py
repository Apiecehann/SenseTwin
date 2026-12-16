"""Synthetic arrays exercise failure gates only. No simulation evidence is generated here."""

import json
from pathlib import Path

import h5py
import numpy as np
import pytest

from sensetwin.envs.sim2real_bench import resolve_task
from sensetwin.envs.sim2real_bench.current import digest, LOCK
from sensetwin.envs.sim2real_bench.multimodal import pipeline
from sensetwin.envs.sim2real_bench.multimodal.geometry import (
    fuse,
    pinhole,
    plane_check,
    rays,
    require_lab,
    unproject_z_mm,
    validate_rig,
)
from sensetwin.envs.sim2real_bench.multimodal.rig import lab_pose, FOV, WRIST_FOV
from sensetwin.envs.sim2real_bench.multimodal.signals import (
    contact_pad,
    newton_contacts,
    organize,
    pre_action_mel,
)
from sensetwin.learning.twin26.data_manifest import (
    DatasetContractError,
    require_current_dataset,
    verify_twin26_dataset,
)


def test_no_future_audio():
    wave = np.zeros(1600 * 6, dtype="f")
    silence = pre_action_mel(wave)
    wave[3200:4800] = np.linspace(0.0, 1.0, 1600)
    with_signal = pre_action_mel(wave)
    np.testing.assert_array_equal(silence[:3], with_signal[:3])
    assert np.any(silence[3] != with_signal[3])
    with pytest.raises(ValueError):
        pre_action_mel(wave[:-1])


def test_pad_identity_and_domain():
    assert contact_pad("/RobotLeft/left_finger_grip_pad_col") == "left_pad_left"
    assert contact_pad("/RobotRight/right_finger_neote_housing_col") is None
    assert contact_pad("/Robot/left_pad/contact") == "pad_left"
    rows = np.array([[0, 0, 2, 0, 3], [0, 0, 0, 0, 2], [1, 1, 100, 0, 10]], float)
    accepted, loads, n = organize(rows, 2, False)
    assert n == 1 and len(accepted) == 2
    np.testing.assert_array_equal(loads, [[5, 0], [0, 0]])
    for index, value in [(0, 2), (1, 2), (0, 0.2), (4, -1), (3, np.nan)]:
        broken = rows.copy()
        broken[0, index] = value
        with pytest.raises(ValueError):
            organize(broken, 2, False)
    with pytest.raises(ValueError):
        newton_contacts({"contacts": np.zeros((1, 16)), "labels": ["table"]}, 2, False)


def test_depth_convention_and_source_pixels():
    extrinsic = np.eye(4)[None].copy()
    extrinsic[0, :3, 3] = [0.4, 0.0, 0.5]
    dirs = rays([pinhole(215.0)])
    depth = np.full((1, 224, 224), 500, "u2")
    rgb = np.random.default_rng(3).integers(256, size=(1, 224, 224, 3), dtype="u1")
    assert plane_check(depth[0], dirs[0], extrinsic[0])["z"] == 1
    with pytest.raises(ValueError):
        plane_check(depth[0] * np.linalg.norm(dirs[0], axis=-1), dirs[0], extrinsic[0])
    cloud, ids = fuse(rgb, depth, extrinsic, dirs, 3)
    assert len(set(ids)) == 2048
    np.testing.assert_allclose(cloud[:, 3:], rgb.reshape(-1, 3)[ids] / 255.0, atol=1e-6)
    np.testing.assert_allclose(
        cloud[:, :3], unproject_z_mm(depth, dirs, extrinsic).reshape(-1, 3)[ids], atol=1e-6
    )
    np.testing.assert_array_equal(fuse(rgb, depth, extrinsic, dirs, 3)[1], ids)
    with pytest.raises(ValueError):
        fuse(rgb, depth * 0, extrinsic, dirs, 3)


def test_camera_profile_and_timing():
    K = np.stack([pinhole(112.0 / np.tan(np.deg2rad(v) / 2)) for v in (FOV, WRIST_FOV)])
    require_lab(K, lab_pose())
    with pytest.raises(ValueError):
        require_lab(K, np.eye(4))
    invalid = K.copy()
    invalid[1, 0, 0] += 1
    with pytest.raises(ValueError):
        require_lab(invalid, lab_pose())
    n = 3
    ts = np.ones((n, 2, 4))
    ts[:, :, :3] = np.arange(n)[:, None, None] / 30
    poses = np.broadcast_to(lab_pose(), (n, 2, 4, 4)).copy()
    data = dict(
        state=np.ones((n, 8)),
        cameras=("scene", "wrist"),
        rgb=np.ones((n, 2, 224, 224, 3), "u1"),
        depth_mm=np.ones((n, 2, 224, 224), "u2"),
        K=K,
        T=poses,
        timing=ts,
        index=np.arange(n),
    )
    with pytest.raises(ValueError, match="Static wrist"):
        validate_rig(data, False)
    ts[2, 1, 2] += 0.01
    with pytest.raises(ValueError, match="clock"):
        validate_rig(data, False)


def verdict(code):
    task = resolve_task(code)
    return dict(
        code=code,
        task_id=task.task_id,
        version=task.version,
        mode=task.mode,
        case=0,
        passed=None if code in ("O03", "O04") else True,
        lock_sha256=digest(LOCK),
    )


def test_pilot_is_not_a_training_dataset(tmp_path):
    d = verdict("D01")
    path = tmp_path / "pilot.h5"
    with h5py.File(path, "w") as h:
        h.attrs["manifest"] = json.dumps(
            dict(
                source=dict(task_id=d["task_id"], task_version=d["version"]),
                sim2real_contract=dict(collection_split="pilot"),
            )
        )
    with pytest.raises(DatasetContractError, match="train"):
        require_current_dataset(path)
    with pytest.raises(DatasetContractError, match="collection_split"):
        verify_twin26_dataset(path)


@pytest.mark.parametrize("code", ("O03", "O04"))
def test_calibration_and_replay_restrictions(code):
    record = verdict(code)
    task = resolve_task(code)
    pipeline.validate_record(task, record, 0)
    for altered in [dict(passed=True), dict(lock_sha256="stale"), dict(case=1), dict(version="obsolete")]:
        with pytest.raises(ValueError):
            pipeline.validate_record(task, {**record, **altered}, 0)
    if code == "O04":
        with pytest.raises(ValueError):
            pipeline.collect(task, Path("."))


@pytest.mark.skipif(__import__("sys").platform == "win32", reason="tx8 uses POSIX locking")
def test_no_resampling_on_resume(tmp_path, monkeypatch):
    root = tmp_path / "bundle"
    root.mkdir()
    out = tmp_path / "out"
    raw = out / "raw/A03"
    raw.mkdir(parents=True)
    task = resolve_task("A03")
    monkeypatch.setattr(pipeline, "verify", lambda *args: None)
    monkeypatch.setattr(pipeline, "execute", lambda *a, **kw: pytest.fail("expert rerun"))
    pipeline.publish(raw / "result.json", {**verdict("A03"), "passed": False})
    with pytest.raises(FileExistsError):
        pipeline.collect(task, out, root=root)
    saved = pipeline.collect(task, out, root=root, resume=True)
    assert saved["stage"] == "expert_failed" and not saved["episodes"]
    pipeline.publish(raw / "result.json", verdict("A03"))
    with pytest.raises(ValueError, match="evidence changed"):
        pipeline.collect(task, out, root=root, resume=True)
    assert pipeline.read(out / "progress/A03.json")["stage"] == "expert_failed"
