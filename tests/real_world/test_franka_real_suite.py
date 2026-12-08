"""Comprehensive regression suite for Franka FR3 real-world drivers, safety, collector->trainer, hand-eye, and doctor."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import h5py
import numpy as np
import pytest

from real_world.aligner import SenseTwinObservationAligner, normalize_handeye_transform
from real_world.calibration.handeye_charuco import (
    compute_handeye_residuals,
    cross_check_reprojection,
    save_handeye_solution,
    solve_handeye,
)
from real_world.config import (
    FrankaArmConfig,
    OpticalTactileConfig,
    RealHardwareConfig,
    RealSenseViewConfig,
    SafetyConfig,
    load_hardware_config,
)
from real_world.doctor import run_hardware_doctor
from real_world.robots import validate_policy_for_embodiment
from real_world.drivers.franka_deoxys import DeoxysFrankaArm
from real_world.drivers.realsense_rgbd import RealSenseRGBDCamera
from real_world.drivers.robotiq_modbus import (
    ModbusExceptionError,
    RobotiqModbusGripper,
    append_crc,
    crc16_modbus,
)
from real_world.drivers.spacemouse import SpaceMouseTeleop
from real_world.drivers.tactile_optical import OpticalTactileSensor
from real_world.drivers.time_buffer import TimeBuffer
from real_world.rotation import (
    adjust_intrinsics_rotate_180,
    encode_eef_state,
    matrix_to_quat_xyzw,
    matrix_to_rotvec,
    quat_xyzw_to_matrix,
    rotate_optical_extrinsics_180,
    rotvec_to_matrix,
)
from real_world.safety import (
    SafetyStopError,
    SourceFreshnessTracker,
    check_tracking_error,
    clamp_cartesian_delta,
    limit_joint_delta,
)
from real_world.specs import CameraCalibration, RealObservationFrame
from real_world.station import RealHardwareStation
from real_world.teleop_collector import RealEpisodeBuffer, append_episode_to_hdf5
from sensetwin.paths import CONFIGS_DIR, REPO_ROOT


def test_handeye_flange_vs_ee_and_rotated_180_ray_consistency(tmp_path: Path) -> None:
    fixed_mm = np.eye(4, dtype=np.float64)
    fixed_mm[:3, 3] = [993.666785, 627.021841, 158.149794]
    wrist_mm = np.eye(4, dtype=np.float64)
    wrist_mm[:3, 3] = [62.703026, -51.867943, -115.190509]
    np.save(tmp_path / "hand_eye_fixed.npy", fixed_mm)
    np.save(tmp_path / "hand_eye_wrist.npy", wrist_mm)
    (tmp_path / "handeye_report_wrist.json").write_text(
        json.dumps({"kind": "T_cam2flange", "npy_unit": "mm"}),
        encoding="utf-8",
    )

    loaded = SenseTwinObservationAligner.load_franka_handeye_defaults(tmp_path)
    assert loaded["wrist_frame"] == "flange"
    np.testing.assert_allclose(loaded["scene_T_base"][:3, 3], [0.9936668, 0.6270218, 0.1581498], atol=1e-5)
    np.testing.assert_allclose(loaded["wrist_T_flange"][:3, 3], [0.0627030, -0.0518679, -0.1151905], atol=1e-5)
    np.testing.assert_allclose(
        normalize_handeye_transform(loaded["scene_T_base"], unit="m"),
        loaded["scene_T_base"],
        atol=1e-6,
    )

    # Non-identity tool transform F_T_EE (0.19 m along Z): wrist cloud must follow flange_to_base, NOT ee_to_base!
    aligner = SenseTwinObservationAligner(
        fps_points=1,
        workspace_bounds=((-2.0, -2.0, -2.0), (2.0, 2.0, 2.0)),
    )
    k_raw = np.array([[100.0, 0.0, 4.0], [0.0, 100.0, 3.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    t_cam2flange = np.eye(4, dtype=np.float32)
    t_cam2flange[:3, 3] = [0.06, -0.05, -0.11]

    flange_to_base = np.eye(4, dtype=np.float32)
    flange_to_base[:3, 3] = [0.40, 0.0, 0.50]
    f_t_ee = np.eye(4, dtype=np.float32)
    f_t_ee[2, 3] = 0.19
    ee_to_base = flange_to_base @ f_t_ee

    # Single valid off-axis pixel at (u=1, v=2) with depth=0.5 m in an 8x6 image
    rgb_raw = np.full((6, 8, 3), 180, dtype=np.uint8)
    depth_raw = np.zeros((6, 8), dtype=np.float32)
    depth_raw[2, 1] = 0.50

    cal_raw = {"wrist": CameraCalibration("wrist", k_raw, t_cam2flange, frame="flange")}
    out_raw = aligner.align_frame(
        RealObservationFrame(
            1.0,
            np.zeros(7, dtype=np.float32),
            0.04,
            {"wrist": rgb_raw},
            {"wrist": depth_raw},
            ee_to_base=ee_to_base,
            flange_to_base=flange_to_base,
        ),
        cal_raw,
    )
    pt_unrotated = out_raw["sensors"]["pointcloud_fused:workspace"][0, :3]

    # Now rotate the RGB-D image 180 degrees while keeping the unrotated calibration (`calibrated_in_rotated_frame=False`):
    # `adjust_intrinsics_rotate_180` + `rotate_optical_extrinsics_180` MUST produce the exact same 3D base-frame point!
    rgb_rot = np.rot90(rgb_raw, 2)
    depth_rot = np.rot90(depth_raw, 2)
    k_rot = adjust_intrinsics_rotate_180(k_raw, 8, 6)
    tf_rot = rotate_optical_extrinsics_180(t_cam2flange)
    cal_rot = {"wrist": CameraCalibration("wrist", k_rot, tf_rot, frame="flange")}
    out_rot = aligner.align_frame(
        RealObservationFrame(
            1.0,
            np.zeros(7, dtype=np.float32),
            0.04,
            {"wrist": rgb_rot},
            {"wrist": depth_rot},
            ee_to_base=ee_to_base,
            flange_to_base=flange_to_base,
        ),
        cal_rot,
    )
    pt_rotated = out_rot["sensors"]["pointcloud_fused:workspace"][0, :3]
    np.testing.assert_allclose(pt_rotated, pt_unrotated, atol=1e-5)
    # Verify it did NOT use ee_to_base (which is 0.19 m higher in Z!)
    assert abs(float(pt_unrotated[2]) - float((ee_to_base @ t_cam2flange)[2, 3] + 0.50)) > 0.15


def test_so3_near_pi_mixed_sign_axis_and_eef_encodings() -> None:
    # Codex P2: half-turn (pi rad) about mixed-sign axis with zero X component: (0, 1, -1)/sqrt(2)
    axis = np.array([0.0, 1.0, -1.0], dtype=np.float64) / np.sqrt(2.0)
    rot_pi = rotvec_to_matrix((axis * np.pi).astype(np.float32))
    recovered_rv = matrix_to_rotvec(rot_pi)
    np.testing.assert_allclose(rotvec_to_matrix(recovered_rv), rot_pi, atol=1e-5)

    for axis_cand in (
        np.array([1.0, -1.0, 0.0]) / np.sqrt(2.0),
        np.array([-1.0, 0.0, 1.0]) / np.sqrt(2.0),
        np.array([1.0, -2.0, 2.0]) / 3.0,
    ):
        r_mat = rotvec_to_matrix((axis_cand * np.pi).astype(np.float32))
        np.testing.assert_allclose(rotvec_to_matrix(matrix_to_rotvec(r_mat)), r_mat, atol=1e-5)

    rv = np.array([0.2, -0.35, 0.5], dtype=np.float32)
    rot = rotvec_to_matrix(rv)
    np.testing.assert_allclose(matrix_to_rotvec(rot), rv, atol=1e-5)
    quat = matrix_to_quat_xyzw(rot)
    np.testing.assert_allclose(quat_xyzw_to_matrix(quat), rot, atol=1e-5)

    pose = np.eye(4, dtype=np.float32)
    pose[:3, :3] = rot
    pose[:3, 3] = [0.42, -0.11, 0.28]
    s8 = encode_eef_state(pose, 0.03, 8)
    s10 = encode_eef_state(pose, 0.03, 10)
    np.testing.assert_allclose(s10[3:9], np.concatenate([rot[:, 0], rot[:, 1]]), atol=1e-6)
    assert s8[-1] == pytest.approx(0.03)


def test_fr3_vs_panda_joint_limits_stateless_cartesian_and_nan_safety_rejection() -> None:
    # Codex P1 #3: FR3 joint 6 at 4.3 rad is valid on FR3 and MUST hold with zero snap,
    # whereas on Panda it is > 0.08 rad outside Panda's 3.7525 rad limit and MUST raise SafetyStopError!
    q_fr3 = np.array([0.0, -0.5, 0.0, -2.0, 0.0, 4.30, 0.7], dtype=np.float32)
    bounded_fr3, clamped = limit_joint_delta(q_fr3, q_fr3, max_delta_rad=0.08, robot_model="fr3")
    assert clamped is False
    np.testing.assert_allclose(bounded_fr3, q_fr3, atol=1e-6)

    with pytest.raises(SafetyStopError, match="outside 'panda' envelope"):
        limit_joint_delta(q_fr3, q_fr3, max_delta_rad=0.08, robot_model="panda")

    with pytest.raises(SafetyStopError, match="tracking error"):
        check_tracking_error(q_fr3, q_fr3 + 0.20, max_tracking_error_rad=0.15)

    # Codex P1 #10: Blocked contact at x=0.40 followed by zero stick input MUST emit 0.0 m delta!
    cur_blocked = np.array([0.40, 0.0, 0.25], dtype=np.float32)
    for _ in range(3):
        _, eff_push, _ = clamp_cartesian_delta(cur_blocked, np.array([0.03, 0.0, 0.0]), np.zeros(3))
        assert eff_push[0] == pytest.approx(0.03)
    _, eff_release, _ = clamp_cartesian_delta(cur_blocked, np.zeros(3), np.zeros(3))
    np.testing.assert_allclose(eff_release, np.zeros(3), atol=1e-7)

    # Codex P2: NaN or negative safety thresholds rejected at construction
    with pytest.raises(ValueError, match="finite and positive"):
        SafetyConfig(state_stale_after_s=float("nan"))
    with pytest.raises(ValueError, match="strictly below"):
        SafetyConfig(workspace_low_m=(0.5, 0.0, 0.0), workspace_high_m=(0.4, 0.1, 0.2))

    # Codex P1 #5: Polling the same packet_token does NOT refresh receive timestamp
    tracker = SourceFreshnessTracker(stale_after_s=0.20)
    assert tracker.observe(100.0, 1.00, packet_token="pkt1") is True
    assert tracker.observe(100.0, 1.15, packet_token="pkt1") is False
    with pytest.raises(SafetyStopError, match="no new packet"):
        tracker.require_fresh(1.25)


class _ChunkedSerial:
    """Serial stub supporting partial `read(n)` calls across queued response frames."""

    def __init__(self, frames: list[bytes]) -> None:
        self._buf = bytearray(b"".join(frames))
        self.writes: list[bytes] = []
        self.closed = False

    def reset_input_buffer(self) -> None:
        pass

    def flush(self) -> None:
        pass

    def write(self, data: bytes) -> int:
        self.writes.append(bytes(data))
        return len(data)

    def read(self, size: int) -> bytes:
        chunk = bytes(self._buf[:size])
        del self._buf[:size]
        return chunk

    def close(self) -> None:
        self.closed = True


def _robotiq_read_reply(status: int, fault: int, req_pos: int, pos: int, current: int = 0, slave: int = 9) -> bytes:
    return append_crc(bytes((slave, 0x04, 0x06, status, 0x00, fault, req_pos, pos, current)))


def _robotiq_write_ack(slave: int = 9) -> bytes:
    return append_crc(bytes((slave, 0x10, 0x03, 0xE8, 0x00, 0x03)))


def test_robotiq_modbus_watchdog_recovery_exception_frame_and_ready_gate() -> None:
    fake = _ChunkedSerial([
        _robotiq_read_reply(0x31, 0x09, 120, 120),
        _robotiq_read_reply(0x31, 0x00, 120, 120),
        _robotiq_write_ack(),
    ])
    gripper = RobotiqModbusGripper("/dev/ttyUSB99", serial_handle=fake)
    gripper.connect(activate=False)
    assert len(fake.writes) == 2
    assert all(w[1] == 0x04 for w in fake.writes)

    gripper.move_open_fraction(1.0, speed=200, force=40)
    write_frame = fake.writes[-1]
    assert write_frame[9:11] == bytes((0x00, 0x00))
    assert crc16_modbus(write_frame[:-2]) == (write_frame[-2] | (write_frame[-1] << 8))

    # 5-byte Modbus exception reply (`0x84`, illegal data address `0x02`) raises ModbusExceptionError immediately
    exc_serial = _ChunkedSerial([append_crc(bytes((9, 0x84, 0x02)))])
    exc_gripper = RobotiqModbusGripper("/dev/ttyUSB99", serial_handle=exc_serial)
    with pytest.raises(ModbusExceptionError) as exc_info:
        exc_gripper.read_state()
    assert exc_info.value.exception_code == 0x02

    # Inactive gripper (`gact=0`) rejected by connect(activate=False)
    inactive_serial = _ChunkedSerial([_robotiq_read_reply(0x00, 0x00, 0, 0)])
    inactive_gripper = RobotiqModbusGripper("/dev/ttyUSB99", serial_handle=inactive_serial)
    with pytest.raises(RuntimeError, match="not ready"):
        inactive_gripper.connect(activate=False)


def test_deoxys_arm_flange_pose_no_gripper_open_on_hold_and_fault_termination() -> None:
    flange = np.eye(4, dtype=np.float64)
    flange[:3, 3] = [0.42, -0.15, 0.50]
    f_t_ee = np.eye(4, dtype=np.float64)
    f_t_ee[2, 3] = 0.19
    o_t_ee = flange @ f_t_ee

    state_msg = SimpleNamespace(
        q=[0.0, -0.5, 0.0, -2.2, 0.0, 4.30, 0.7],  # Valid FR3 q6 = 4.30 rad!
        O_T_EE=o_t_ee.T.ravel().tolist(),
        F_T_EE=f_t_ee.T.ravel().tolist(),
        O_F_ext_hat_K=[1.0, -2.0, 5.5, 0.1, 0.2, -0.1],
        time=SimpleNamespace(toSec=10, toNSec=10_500_000_000),
    )
    gripper_moves: list[float] = []
    controls: list[tuple[str, list[float]]] = []
    terminated: list[bool] = []

    fake_iface = SimpleNamespace(
        _state_buffer=[state_msg],
        _gripper_publisher=SimpleNamespace(send_move=lambda w: gripper_moves.append(w)),
        _gripper_state_buffer=[SimpleNamespace(width=0.021)],
        control=lambda controller_type, action, controller_cfg=None: controls.append((controller_type, list(action))),
        request_stop=lambda: terminated.append(True),
    )

    cfg = FrankaArmConfig(robot_model="fr3", gripper_backend="deoxys_zmq", gripper_max_width_m=0.085)
    arm = DeoxysFrankaArm(cfg, interface=fake_iface)

    q, grip_measured, ee_mat = arm.read_state()
    flange_mat = arm.read_flange_pose()
    assert q[5] == pytest.approx(4.30)
    assert grip_measured == pytest.approx(0.021)
    np.testing.assert_allclose(ee_mat[:3, 3], [0.42, -0.15, 0.69], atol=1e-6)
    np.testing.assert_allclose(flange_mat[:3, 3], [0.42, -0.15, 0.50], atol=1e-6)

    # Reject 14D ALOHA action on Franka
    with pytest.raises(SafetyStopError, match="8"):
        arm.send_action(np.zeros(14, dtype=np.float32))

    # Command gripper closed (-1.0 -> 0.0 m); measured width must stay 0.021 m from telemetry!
    bounded_cmd = arm.send_action(np.array([0.0, -0.5, 0.0, -2.2, 0.0, 4.30, 0.7, -1.0], dtype=np.float32))
    assert bounded_cmd[5] == pytest.approx(4.30)
    assert gripper_moves == [0.0]
    assert arm.read_state()[1] == pytest.approx(0.021)

    # stop_motion(hold=True) holds q6=4.30 rad AND sends ZERO gripper commands!
    arm.stop_motion(hold=True)
    assert gripper_moves == [0.0]
    assert controls[-1][0] == "JOINT_IMPEDANCE"
    assert controls[-1][1][5] == pytest.approx(4.30)

    # Stale telemetry during stop_motion(hold=True) MUST call target-free terminate_motion()!
    arm._freshness._last_receive_mono_s -= 10.0
    prev_ctrl_count = len(controls)
    arm.stop_motion(hold=True)
    assert len(controls) == prev_ctrl_count
    assert terminated == [True]


def test_spacemouse_deoxys_reset_rotation_full_stick_and_release_gate() -> None:
    # Codex P1 #4: Upstream Deoxys initializes `rotation` to `diag(-1, 1, -1)` and full-scale `dpos = 0.005`
    deoxys_neutral_rot = np.diag([-1.0, 1.0, -1.0])
    fake_hid = SimpleNamespace(
        _reset_state=0,
        single_click_and_hold=False,
        _enabled=True,
        pos_sensitivity=1.0,
        rot_sensitivity=1.0,
        state={"dpos": np.zeros(3), "rotation": deoxys_neutral_rot.copy()},
        get_controller_state=lambda: fake_hid.state,
    )
    sm = SpaceMouseTeleop(raw_device=fake_hid)

    # Neutral read with `diag(-1, 1, -1)` must emit EXACT zero translation and zero rotation!
    dpos0, drot0, evt0 = sm.read_teleop(now_mono_s=1.0)
    assert evt0 is None
    np.testing.assert_allclose(dpos0, np.zeros(3), atol=1e-7)
    np.testing.assert_allclose(drot0, np.zeros(3), atol=1e-7)

    # Full translation stick (`dpos = 0.005`) must pass deadband and emit `0.025 * 0.6 = 0.015 m`
    fake_hid.state = {"dpos": np.array([0.005, 0.0, 0.0]), "rotation": deoxys_neutral_rot.copy()}
    dpos_full, drot_full, _ = sm.read_teleop(now_mono_s=1.1)
    assert dpos_full[0] == pytest.approx(0.015, abs=1e-6)
    np.testing.assert_allclose(drot_full, np.zeros(3), atol=1e-7)

    # Right button ('open') pauses motion and MUST clear once stick returns to Deoxys neutral `diag(-1, 1, -1)`!
    fake_hid._reset_state = 1
    dpos_p, _, evt_open = sm.read_teleop(now_mono_s=2.0)
    assert evt_open == "open"
    assert sm.release_motion_paused is True
    np.testing.assert_allclose(dpos_p, np.zeros(3))

    fake_hid.state = {"dpos": np.zeros(3), "rotation": deoxys_neutral_rot.copy()}
    sm.read_teleop(now_mono_s=2.6)
    assert sm.release_motion_paused is False


def test_camera_and_tactile_staleness_and_station_partial_startup_cleanup(tmp_path: Path) -> None:
    cam_cfg = RealSenseViewConfig(name="scene", serial="111", frame="base", width=8, height=6)
    cam = RealSenseRGBDCamera(cam_cfg, max_age_s=0.25)
    sample = cam.process_raw_pair(np.zeros((6, 8, 3), dtype=np.uint8), np.ones((6, 8), dtype=np.uint16))
    cam.frames.append(10.0, sample)
    rgb, dep = cam.read_rgbd(now_mono_s=10.10)
    assert rgb.shape == (6, 8, 3) and dep.shape == (6, 8)
    with pytest.raises(RuntimeError, match="stale"):
        cam.read_rgbd(now_mono_s=10.40)

    tac = OpticalTactileSensor(OpticalTactileConfig(name="pad_left"), max_age_s=0.25)
    tac.frames.append(5.0, np.zeros((8, 8, 3), dtype=np.uint8))
    assert tac.read_tactile_rgb(now_mono_s=5.10).shape == (8, 8, 3)
    with pytest.raises(RuntimeError, match="stale"):
        tac.read_tactile_rgb(now_mono_s=5.40)

    # Station leak-safe cleanup: if arm.connect() fails after opening internal resources, arm.close() MUST run!
    np.save(tmp_path / "hand_eye_fixed.npy", np.array([[1, 0, 0, 0.5], [0, 1, 0, 0], [0, 0, 1, 0.4], [0, 0, 0, 1.0]]))
    closed_log: list[str] = []

    class FailingArm:
        def __init__(self, _cfg) -> None:
            pass

        def connect(self) -> None:
            raise SafetyStopError("simulated telemetry timeout after opening sockets")

        def close(self) -> None:
            closed_log.append("arm_closed")

    hw_cfg = RealHardwareConfig(
        handeye_dir=tmp_path,
        cameras=(cam_cfg,),
    )
    station = RealHardwareStation(hw_cfg, arm_factory=FailingArm)
    with pytest.raises(SafetyStopError, match="simulated telemetry timeout"):
        station.open()
    assert closed_log == ["arm_closed"]

    # Depth-enabled camera without calibrated hand-eye must fail before opening hardware
    empty_dir = tmp_path / "no_cal"
    empty_dir.mkdir()
    station_missing_cal = RealHardwareStation(RealHardwareConfig(handeye_dir=empty_dir, cameras=(cam_cfg,)))
    with pytest.raises(FileNotFoundError, match="scene_T_base"):
        station_missing_cal.open()


@pytest.mark.parametrize("action_space", ["joint", "ee"])
def test_collector_hdf5_passes_canonical_export_read_dataset(tmp_path: Path, action_space: str) -> None:
    """Codex P1 #1, #2, #7: Verify collected HDF5 archives load cleanly through `sensetwin.learning.export.read_dataset`!"""
    from scripts.collect_real import main as collect_real_main
    from sensetwin.learning.export import read_dataset

    h5_file = tmp_path / f"real_{action_space}.h5"
    rc_collect = collect_real_main([
        "--out", str(h5_file),
        "--task-id", "tac_06_credit_card_pos",
        "--action-space", action_space,
        "--episodes", "2",
        "--max-steps", "6",
        "--tactile", "xense",
        "--dry-run",
    ])
    assert rc_collect == 0

    dataset = read_dataset(h5_file)
    assert str(dataset.space) == action_space
    assert str(dataset.representation) == "absolute"
    assert len(dataset.robot.arms[0].joint_names) == 7
    assert all(row.success is False for row in dataset.rows)
    for row in dataset.rows:
        assert row.state.shape == (6, 8)
        assert row.action.shape == (6, 8)
        assert bool(np.all((row.action[:, 7] >= -1.0) & (row.action[:, 7] <= 1.0)))
        assert row.video["scene"].shape == (6, 120, 160, 3)
        assert row.sensed["pointcloud_fused:workspace"].values.shape == (6, 1024, 6)
        assert row.sensed["tactile:pad_left"].values.shape == (6, 120, 160, 3)


@pytest.mark.parametrize("action_space", ["joint", "ee"])
def test_collector_to_trainer_and_deployer_torch_roundtrip(tmp_path: Path, action_space: str) -> None:
    """Full `collect_real.py` -> `scripts/train.py` -> `scripts/deploy_real.py` end-to-end training & deployment test."""
    pytest.importorskip("torch")
    from scripts.collect_real import main as collect_real_main
    from scripts.deploy_real import main as deploy_real_main
    from scripts.train import main as train_main
    from sensetwin.learning.export import read_dataset
    from sensetwin.learning.policies import samples_from

    h5_file = tmp_path / f"real_train_{action_space}.h5"
    assert collect_real_main([
        "--out", str(h5_file),
        "--task-id", "tac_06_credit_card_pos",
        "--action-space", action_space,
        "--episodes", "2",
        "--max-steps", "6",
        "--tactile", "none",
        "--mark-success",
        "--dry-run",
    ]) == 0

    dataset = read_dataset(h5_file)
    assert all(row.success is True for row in dataset.rows)
    samples = samples_from(dataset, observation_keys=("policy",))
    assert samples.observation.shape == (12, 8)
    assert samples.action.shape == (12, 8)

    out_run = tmp_path / f"trained_{action_space}"
    rc_train = train_main([
        "--dataset", str(h5_file),
        "--run-root", str(out_run),
        "--steps", "1",
        "--batch-size", "4",
        "--chunk", "4",
        "--device", "cpu",
    ])
    assert rc_train == 0
    ckpt_candidates = sorted(out_run.rglob("*.pt"))
    assert ckpt_candidates, f"No checkpoint produced under {out_run}"

    rc_deploy = deploy_real_main([
        "--checkpoint", str(ckpt_candidates[0]),
        "--embodiment", "franka",
        "--tactile", "none",
        "--steps", "3",
        "--dry-run",
    ])
    assert rc_deploy == 0


def test_archive_append_guards_intermittent_sensors_and_gap_indexing(tmp_path: Path) -> None:
    from sensetwin.learning.export import read_dataset

    h5_path = tmp_path / "intermittent.h5"
    ep = RealEpisodeBuffer()
    for t_idx in range(4):
        sensors = {"force:ee_wrench_6d": np.ones(6, dtype=np.float32) * t_idx} if t_idx != 2 else {}
        ep.append_step(
            decision_rel_s=0.033 * t_idx,
            state=np.zeros(8, dtype=np.float32),
            action=np.zeros(8, dtype=np.float32),
            eef_state_8d=None,
            images={},
            sensors=sensors,
        )
    idx0 = append_episode_to_hdf5(h5_path, ep, action_space="joint", success=True)
    assert idx0 == 0

    # Delete episode_0000 after adding episode_0001 to create a gap -> next append MUST pick index 2, not collide at 1!
    idx1 = append_episode_to_hdf5(h5_path, ep, action_space="joint", success=False)
    assert idx1 == 1
    with h5py.File(h5_path, "a") as hf:
        del hf["episode_0000"]
    idx2 = append_episode_to_hdf5(h5_path, ep, action_space="joint", success=True)
    assert idx2 == 2

    # Appending a different action_space to an existing archive MUST be rejected without corrupting the archive
    with pytest.raises(ValueError, match="incompatible episode"):
        append_episode_to_hdf5(h5_path, ep, action_space="ee")

    ds = read_dataset(h5_path)
    assert [r.index for r in ds.rows] == [1, 2]
    wrench_series = ds.rows[0].sensed["force:ee_wrench_6d"]
    assert len(wrench_series.values) == 4
    np.testing.assert_array_equal(wrench_series.timing[:, 3], [1.0, 1.0, 0.0, 1.0])


def test_handeye_degenerate_rejection_synthetic_recovery_and_flange_reprojection(tmp_path: Path) -> None:
    # Codex P2: 6 identical poses MUST be rejected instead of returning an identity matrix with 0 residual!
    ident_poses = [np.eye(4, dtype=np.float64) for _ in range(6)]
    with pytest.raises(ValueError, match="Degenerate"):
        solve_handeye("wrist", ident_poses, ident_poses)

    # Well-excited multi-axis poses recover true flange-mounted wrist extrinsics accurately
    true_cam2flange = np.eye(4, dtype=np.float64)
    true_cam2flange[:3, :3] = rotvec_to_matrix(np.array([0.05, -0.08, 3.10], dtype=np.float32))
    true_cam2flange[:3, 3] = [0.062, -0.052, -0.115]
    true_board2base = np.eye(4, dtype=np.float64)
    true_board2base[:3, 3] = [0.48, 0.02, 0.01]

    fks, tcs = [], []
    rng = np.random.default_rng(7)
    for idx in range(10):
        rv = rng.uniform(-0.35, 0.35, size=3).astype(np.float32)
        fk = np.eye(4, dtype=np.float64)
        fk[:3, :3] = rotvec_to_matrix(rv)
        fk[:3, 3] = [0.40 + 0.02 * (idx % 3), -0.10 + 0.03 * (idx // 3), 0.38 + 0.01 * (idx % 2)]
        tc = np.linalg.inv(fk @ true_cam2flange) @ true_board2base
        fks.append(fk)
        tcs.append(tc)

    sol = solve_handeye("wrist", fks, tcs, wrist_parent_frame="flange")
    np.testing.assert_allclose(sol.transform_m, true_cam2flange, atol=1e-5)
    _, json_p = save_handeye_solution(tmp_path / "cal", sol, npy_unit="mm")
    rep_doc = json.loads(json_p.read_text(encoding="utf-8"))
    assert rep_doc["kind"] == "T_cam2flange"
    assert rep_doc["npy_unit"] == "mm"

    # Reprojection cross-check with non-identity F_T_EE (`flange_to_ee_m`)
    f_t_ee = np.eye(4, dtype=np.float64)
    f_t_ee[2, 3] = 0.19
    ee_to_base = fks[0] @ f_t_ee
    scene_to_base = np.eye(4, dtype=np.float64)
    scene_to_base[:3, :3] = np.diag([1.0, -1.0, -1.0])  # Overhead camera looking down (-Z in base)
    scene_to_base[:3, 3] = [0.48, 0.02, 0.85]
    k_scene = np.array([[500.0, 0.0, 320.0], [0.0, 500.0, 240.0], [0.0, 0.0, 1.0]], dtype=np.float64)

    t_board2scene = np.linalg.inv(scene_to_base) @ fks[0] @ true_cam2flange @ tcs[0]
    corners = {}
    for cid in range(6):
        pt = np.array([0.02 * (cid % 3), 0.02 * (cid // 3), 0.0], dtype=np.float64)
        p_s = t_board2scene @ np.append(pt, 1.0)
        if p_s[2] > 0.05:
            corners[cid] = (pt, (k_scene @ (p_s[:3] / p_s[2]))[:2])
    rep = cross_check_reprojection(
        ee_to_base_m=ee_to_base,
        scene_T_base=scene_to_base,
        wrist_T_ee=true_cam2flange,
        scene_k=k_scene,
        wrist_T_board_m=tcs[0],
        common_corners=corners,
        wrist_parent_frame="flange",
        flange_to_ee_m=f_t_ee,
    )
    assert rep["status"] == "consistent"
    assert rep["median_px"] == 0.0
    _, _, med_t, med_a = compute_handeye_residuals("wrist", true_cam2flange, fks, tcs)
    assert med_t < 1e-4 and med_a < 1e-4


def test_pi05_gripper_feedback_scaling_incompatible_checkpoint_gate_and_fault_cleanup() -> None:
    # Codex P1 #8: Reject 14D ALOHA or 22D simulator benchmark checkpoints on 8D Franka BEFORE hardware open
    assert validate_policy_for_embodiment(
        embodiment="franka", space="joint", representation="absolute", obs_dim=8, action_dim=14
    ) is not None
    assert validate_policy_for_embodiment(
        embodiment="franka", space="joint", representation="absolute", obs_dim=22, action_dim=8
    ) is not None
    assert validate_policy_for_embodiment(
        embodiment="franka",
        space="joint",
        representation="absolute",
        obs_dim=8,
        action_dim=8,
        action_names=("left.left_j0", "left.left_j1"),
    ) is not None

    pytest.importorskip("torch")
    from real_world.deploy import RealWorldPolicyRunner
    from real_world.robots import BimanualAloha2RealArm, FrankaRealArm, MockRGBDCamera
    from sensetwin.learning.policies import PI05Config, Pi05Policy

    # Codex P1 #7: Pi0.5 configured with `gripper_max_m=0.039` on a `0.085 m` Robotiq station
    # Commanding `0.0195` (50% opening) sets physical station width to `0.0425 m` (50% of 0.085 m),
    # and the NEXT policy observation MUST report `0.0195` (not `0.0425`)!
    seen_states: list[np.ndarray] = []

    class RoundtripTransport:
        def infer(self, req: dict) -> dict:
            seen_states.append(np.asarray(req["observation/state"], dtype=np.float32).copy())
            act = np.zeros((4, 7), dtype=np.float32)
            act[:, 0] = 0.01
            act[:, 6] = 0.0195  # 50% of 0.039 m
            return {"actions": act}

        def close(self) -> None:
            pass

    cfg = PI05Config(
        state_dim=8,
        action_dim=7,
        chunk_size=4,
        state_group="eef",
        control_mode="delta_eef",
        gripper_max_m=0.039,
    )
    policy = Pi05Policy(cfg, transport_factory=lambda _srv: RoundtripTransport())
    try:
        with pytest.raises(NotImplementedError, match="send_cartesian_delta"):
            RealWorldPolicyRunner.from_policy(policy, BimanualAloha2RealArm(dry_run=True))

        arm = FrankaRealArm(gripper_max_width_m=0.085, dry_run=True)
        runner = RealWorldPolicyRunner.from_policy(
            policy,
            arm,
            cameras={"scene": MockRGBDCamera(), "wrist": MockRGBDCamera()},
            execute_steps=1,
        )
        runner.step_once()
        assert arm.read_state()[1] == pytest.approx(0.0425, abs=1e-5)
        runner.step_once()
        assert seen_states[-1][-1] == pytest.approx(0.0195, abs=1e-5)

        # Codex P1 #5: Zero-step rollout sends NO commands, and faulted rollout calls terminate_motion() ONLY!
        events: list[str] = []
        arm.stop_motion = lambda hold=True: events.append(f"stop:{hold}")  # type: ignore[attr-defined]
        arm.terminate_motion = lambda: events.append("terminate")  # type: ignore[attr-defined]
        runner.run_loop(0)
        assert events == []

        def _fault_read():
            raise SafetyStopError("stale telemetry")

        arm.read_state = _fault_read  # type: ignore[method-assign]
        with pytest.raises(SafetyStopError):
            runner.run_loop(2)
        assert events == ["terminate"]
    finally:
        policy.close()


def test_doctor_strict_live_vs_offline_patches_and_lazy_real_world_import() -> None:
    yaml_path = CONFIGS_DIR / "real_world" / "franka_fr3_fudan.yaml"
    cfg = load_hardware_config(yaml_path)
    assert cfg.franka.robot_model == "fr3"
    assert cfg.cameras[1].frame == "flange"

    # Live doctor without active FCI daemon must return passed=False; offline inventory returns passed=True
    live_ok, _ = run_hardware_doctor(cfg, offline=False, probe_zmq_state=False)
    assert live_ok is False
    off_ok, checks = run_hardware_doctor(cfg, offline=True, probe_zmq_state=False)
    assert off_ok is True
    assert any(c.name == "deoxys_zmq_ports" for c in checks)

    # TimeBuffer helper
    buf: TimeBuffer[int] = TimeBuffer(maxlen=5)
    buf.append(1.0, 10)
    buf.append(1.1, 20)
    assert buf.nearest(1.08, max_dt_s=0.05).value == 20  # type: ignore[union-attr]

    # Codex P1 #11: Both C++ patches MUST parse cleanly under `git apply --numstat`
    for patch_name in ("deoxys_franka_safety_and_osc.patch", "libfranka_fr3_link8_jacobian.patch"):
        patch_path = REPO_ROOT / "docs" / "real_world" / "patches" / patch_name
        proc = subprocess.run(
            ["git", "apply", "--numstat", str(patch_path)],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"{patch_name} failed git apply --numstat: {proc.stderr}"
        assert proc.stdout.strip() != ""

    # Codex P3: Importing `real_world` for `--doctor` must NOT eagerly import `h5py`
    sub = subprocess.run(
        [sys.executable, "-c", "import sys, real_world; assert 'h5py' not in sys.modules"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert sub.returncode == 0, sub.stderr
