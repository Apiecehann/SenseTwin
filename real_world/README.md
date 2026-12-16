# Real-World Deployment, Drivers & Sim-to-Real Alignment (`real_world/`)

This package bridges physical robot hardware (**Franka Research 3 + Robotiq 2F-85 + RealSense D435i/D405 + Dual GelSight Mini / OpenViTac XenseWS + SpaceMouse** or **ALOHA 2**) with trained **SenseTwin** policies and training datasets.

## Module Overview

- [`specs.py`](specs.py) — Canonical `RealObservationFrame` (including live `ee_to_base` & `flange_to_base` `(4, 4)` and `ee_wrench_6d`), `CameraCalibration` (`frame="base" | "flange" | "ee"`), and `RealActionCommand` dataclasses.
- [`interfaces.py`](interfaces.py) — Lightweight `Protocol` definitions (`RealRobotArm`, `RealCartesianArm`, `RealRGBDCamera`, `RealTactileSensor`, `RealTeleopDevice`).
- [`aligner.py`](aligner.py) — `SenseTwinObservationAligner`: normalizes `assets/franka_fr3/handeye/` extrinsics using report metadata (`X_m`, `npy_unit`, `kind="T_cam2flange"`), composes flange-mounted (`O_T_F @ T_cam2flange`) or TCP-mounted (`O_T_EE @ T_cam2ee`) wrist cameras with rotated-frame optical extrinsics consistency, encodes 8D `quat_xyzw` & 10D `rot6d` EEF states, unprojects OpenCV pinhole RGB-D frames into workspace-cropped `(1024, 6)` FPS point clouds, and separates `force:ee_wrench_6d` from `force:jaw_6d`.
- [`safety.py`](safety.py) — Model-aware (`fr3` vs `panda`) single-step joint delta + limit envelope intersection, `0.15 rad` tracking-error E-stop, live-pose-anchored Cartesian AABB bounds, and packet-deduplicated `SourceFreshnessTracker`.
- [`config.py`](config.py) & [`station.py`](station.py) — Validated YAML hardware topology loader (`configs/real_world/franka_fr3_fudan.yaml`) with `SENSETWIN_*` env overrides and leak-safe `RealHardwareStation` context manager.
- [`drivers/`](drivers/__init__.py) — Lazy-imported physical drivers:
  - [`franka_deoxys.py`](drivers/franka_deoxys.py) — `DeoxysFrankaArm` (`has_gripper=False` gripper ZMQ isolation, `read_flange_pose()`, joint + `OSC_POSE` Cartesian delta, fresh-state `stop_motion(hold=True)` / fault `terminate_motion()`, Python 3.12+ compatibility).
  - [`robotiq_modbus.py`](drivers/robotiq_modbus.py) — `RobotiqModbusGripper` (USB-RS485 Modbus-RTU with `0x09` watchdog recovery, 5-byte Modbus exception parsing, echo verification, and `/proc` port-owner check).
  - [`realsense_rgbd.py`](drivers/realsense_rgbd.py) — `RealSenseRGBDCamera` (hardware-aligned `RGB8` + metric `float32` depth, owned buffer copies, frame staleness gate, and `rotate_180` geometry).
  - [`tactile_optical.py`](drivers/tactile_optical.py) — `OpticalTactileSensor` (`xensesdk` `Rectify` and V4L2/OpenCV GelSight Mini reader with owned copies and staleness gate).
  - [`spacemouse.py`](drivers/spacemouse.py) — `SpaceMouseTeleop` (normalized Deoxys full-scale `dpos` & incremental `rotation` wrapper with open-release neutral pause guard).
- [`teleop_collector.py`](teleop_collector.py) — 30 Hz SpaceMouse teleoperation recorder writing `scripts/train.py`-ready HDF5 archives for both `--action-space joint` and `--action-space ee` (`scripts/collect_real.py`).
- [`calibration/handeye_charuco.py`](calibration/handeye_charuco.py) — Multi-solver (`TSAI`/`PARK`/`HORAUD`/`ANDREFF` + pure-NumPy `PARK`) ChArUco hand-eye calibration with multi-axis rotational excitation checks and `F_T_EE` / lens-distortion reprojection cross-checker (`scripts/calibrate_handeye.py`).
- [`doctor.py`](doctor.py) — Zero-motion, passive read-only hardware preflight (`scripts/deploy_real.py --doctor` for strict live readiness; `--doctor --offline` for static host inventory).
- [`deploy.py`](deploy.py) — `RealWorldPolicyRunner`: 30 Hz temporal action-chunking closed-loop execution harness supporting joint-space (`abs_joint`, `relative_joint`, `delta_joint`), local Cartesian (`ee`/`absolute`), and remote Cartesian (`delta_eef`) policies.

See [`docs/real_world/franka_fudan_runbook.md`](../docs/real_world/franka_fudan_runbook.md) for the complete physical station checklist and C++ `libfranka` / Deoxys patches.

## CLI Quick Reference

```bash
# 1) Zero-motion passive hardware preflight (add --offline when franka-interface is stopped)
.venv/bin/python scripts/deploy_real.py \
  --doctor \
  --hardware-config configs/real_world/franka_fr3_fudan.yaml

# 2) Dry-run verification (joint or delta_eef Pi0.5 / local checkpoint)
.venv/bin/python scripts/deploy_real.py \
  --policy-config configs/policies/pi05_vision_delta_eef.yaml \
  --embodiment franka --dry-run

# 3) Live 30 Hz policy deployment
.venv/bin/python scripts/deploy_real.py \
  --checkpoint outputs/policies/<run-dir>/policy.pt \
  --hardware-config configs/real_world/franka_fr3_fudan.yaml \
  --chunk-execute-steps 8 --steps 300 --device cuda:0

# 4) 30 Hz SpaceMouse teleoperation into scripts/train.py-compatible HDF5 dataset
.venv/bin/python scripts/collect_real.py \
  --hardware-config configs/real_world/franka_fr3_fudan.yaml \
  --task-id real_franka_teleop \
  --action-space joint \
  --out outputs/real_demos/real_franka_teleop_episodes.h5 \
  --mark-success
```
