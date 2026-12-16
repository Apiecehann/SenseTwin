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


@pytest.mark.parametrize(
    "code,hz,start", [("T02", 2000, 0), ("T03", 1200, 1), ("O02", 4000, 1), ("O05", 4000, 0)]
)
def test_fixture_never_uses_future_tick(code, hz, start):
    from sensetwin.envs.sim2real_bench.multimodal.fixture_data import check_ticks

    ticks = np.arange(start, start + 42) * hz // 30
    ts = check_ticks(code, ticks, hz)
    lag = ts - ticks[:-1] / hz
    assert np.all(lag >= -1e-14) and np.max(lag) < 1 / hz
    for invalid in (ticks[:1], ticks.astype(float), ticks + 1):
        with pytest.raises(ValueError, match="last completed"):
            check_ticks(code, invalid, hz)
    with pytest.raises(ValueError, match="last completed"):
        check_ticks(code, ticks, hz + 1)


def test_fixture_actions_cannot_be_joint_targets(tmp_path):
    from sensetwin.envs.sim2real_bench.multimodal.fixture_data import FixtureDataset, FIXTURES

    assert set(pipeline.FIXTURE_SCRIPTS) == set(FIXTURES)
    for code, dim in FIXTURES.items():
        d = verdict(code)
        path = tmp_path / f"{code}.h5"
        with h5py.File(path, "w") as h:
            h.attrs["manifest"] = json.dumps(
                dict(
                    source=dict(code=code, task_id=d["task_id"], task_version=d["version"]),
                    space="jaw_fixture",
                    sim2real_contract=dict(collection_split="pilot"),
                    render=dict(native_hz=4000),
                )
            )
        with pytest.raises(DatasetContractError, match="train"):
            require_current_dataset(path)
        with pytest.raises(DatasetContractError, match="FixtureDataset"):
            verify_twin26_dataset(path, inspect_pilot=True)
    with h5py.File(path, "a") as h:
        ep = h.create_group("episode_0000")
        ep["timestamp"] = [0.0]
        ep["native/decision_ticks"] = [0, 133]
        ep["native/motor_controls"] = np.arange(134 * dim).reshape(134, dim)
        ep["native/command"] = np.arange(dim)[None]
        ep["action"] = np.arange(dim, dtype="f")[None]
    assert len(FixtureDataset(path)) == 1
    with h5py.File(path, "a") as h:
        h["episode_0000/native/command"][0, 1] += 1
    with pytest.raises(ValueError, match="command alignment"):
        FixtureDataset(path)


def test_only_isolated_raw_audio_evidence(tmp_path):
    from sensetwin.envs.sim2real_bench.multimodal.native_evidence import export_native, native_tracks, pcm16
    import wave

    raw = tmp_path / "A03"
    folder = raw / "A03/000"
    folder.mkdir(parents=True)
    pcm = np.arange(4 * 1600, dtype="<i2")
    with wave.open(str(folder / "mic.wav"), "wb") as f:
        f.setparams((1, 2, 48000, len(pcm), "NONE", "not compressed"))
        f.writeframes(pcm.tobytes())
    snippet = pcm[1600:4800][None]
    np.savez(folder / "trial.npz", path=np.arange(16).reshape(4, 4), fed=snippet, raw=snippet)
    pipeline.publish(folder / "trial.json", dict(mode="normal", clips=[dict(shake=1, stop=3, decision=3)]))
    record = dict(
        code="A03",
        task_id=resolve_task("A03").task_id,
        version=resolve_task("A03").version,
        case=0,
        expert={**verdict("A03"), "passed": False},
        inventory=pipeline.inventory(raw),
        gap="no arm",
    )
    result = export_native(raw, record, tmp_path)
    assert result["training_admitted"] is False
    assert result["listening_samples"] == [[1600, 4800, 4800]]
    from sensetwin.envs.sim2real_bench.multimodal.native_evidence import NativeAudioDataset

    ds = NativeAudioDataset(tmp_path / result["file"])
    assert len(ds) == 3 and ds[0]["end_sample"] == 1600
    assert ds[0]["audio_mel"].shape == (1, 64, 16)
    np.testing.assert_array_equal(ds[1]["preceding_pcm16"], pcm[1600:3200])
    with pytest.raises(IndexError):
        ds[len(ds)]
    with h5py.File(tmp_path / result["file"], "a") as h:
        h["audio/mic/end_sample"][1] += 1
    with pytest.raises(ValueError, match="timeline"):
        NativeAudioDataset(tmp_path / result["file"])
    with h5py.File(tmp_path / result["file"], "a") as h:
        h["audio/mic/end_sample"][1] -= 1
        h["audio/other"] = h["audio/mic"]
    with pytest.raises(ValueError, match="independent"):
        NativeAudioDataset(tmp_path / result["file"])
    np.testing.assert_array_equal(pcm16(tmp_path / "diagnostics" / result["clips"][0]["file"]), pcm)
    with h5py.File(tmp_path / result["file"], "r") as h:
        assert json.loads(h.attrs["manifest"])["source"]["expert"]["passed"] is False
        np.testing.assert_array_equal(h["audio/mic/end_sample"][:], [1600, 3200, 4800])
        assert "episode_0000" not in h
    with pytest.raises(ValueError, match="Expected native"):
        native_tracks(raw, {**record, "code": "O04"})
    np.savez(folder / "trial.npz", path=np.arange(12).reshape(3, 4))
    with pytest.raises(ValueError, match="clock mismatch"):
        native_tracks(raw, record)


def test_audio_window_cannot_use_future_or_another_recording():
    from sensetwin.envs.sim2real_bench.multimodal.native_evidence import decision_windows

    pcm = np.arange(1600 * 20, dtype="<i2")
    event = dict(frame=1, decision=13)
    trial = dict(mode="normal", events=[event])
    fed = {"trial/fed": pcm[1600 : 13 * 1600][None]}
    assert decision_windows("A05", trial, pcm, fed).tolist() == [[1600, 20800, 20800]]
    with pytest.raises(ValueError, match="waveform"):
        decision_windows("A05", trial, pcm[::-1], fed)
    event["decision"] = 12
    with pytest.raises(ValueError, match="past the decision"):
        decision_windows("A05", trial, pcm, fed)


def test_o01_uses_next_control_and_omits_terminal_action(tmp_path):
    from sensetwin.envs.sim2real_bench.multimodal.native_evidence import native_tracks

    for name in ("demos", "inputs"):
        (tmp_path / name).mkdir()
    n = 12
    ctrl = np.arange(n * 5, dtype="f").reshape(n, 5)
    np.savez(tmp_path / "demos/0000.npz", controls=ctrl, pcm=np.arange(n * 480, dtype="<i2"))
    args = dict(
        state=ctrl[:, :2], force=ctrl[:, 2:3], mel=np.ones((n, 64)), images=np.ones((3, 64, 64, 4), "u1")
    )
    dest = tmp_path / "inputs/0000.npz"
    np.savez(dest, actions=np.roll(ctrl[:, :2], -1, axis=0), **args)
    record = dict(code="O01", inventory=pipeline.inventory(tmp_path))
    data, _ = native_tracks(tmp_path, record)
    np.testing.assert_array_equal(data["inputs/actions"], ctrl[1:, :2])
    np.testing.assert_array_equal(data["inputs/image_tick"], [0, 5, 10])
    np.savez(dest, actions=ctrl[:, :2], **args)
    with pytest.raises(ValueError, match="offset"):
        native_tracks(tmp_path, record)
