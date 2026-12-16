# Franka Research 3 Physical Station Runbook (`real_world/`)

This runbook distills the verified hardware startup, safety invariants, and calibration procedures for the Franka Research 3 + Robotiq 2F-85 + RealSense D435i/D405 + GelSight Mini / OpenViTac XenseWS station.

---

## 1. Hardware & Network Topology

| Component | Connection | Default Address / Serial | Notes |
| :--- | :--- | :--- | :--- |
| **Franka Research 3 (FCI)** | Dedicated 1 kHz Ethernet | `172.16.0.2` (Host NIC `172.16.0.1`) | Unlock joints & enable **FCI ON** in Desk (`https://172.16.0.2`) |
| **Deoxys `franka-interface`** | Local ZMQ | Arm PUB `5556`, Arm SUB `5555` | Exactly **one** instance allowed per host |
| **Robotiq 2F-85 Gripper** | USB-RS485 Modbus-RTU | `/dev/ttyUSB0`, `115200 8N1`, Slave `9` | Direct `robotiq_usb` or via ZMQ `5557/5558` bridge |
| **Scene Camera (D435i)** | USB 3 | Serial `348522071103` (`frame: base`) | Fixed eye-to-hand RGB-D (`640x480 @ 30 Hz`) |
| **Wrist Camera (D405)** | USB 3 | Serial `352122270991` (`frame: flange`, `rotate_180: true`) | Flange-mounted (`O_T_F = O_T_EE @ inv(F_T_EE)`); `(cx, cy)` auto-flipped |
| **SpaceMouse** | USB / Wireless HID | Vendor `0x256F` (3Dconnexion) | Left = close, Right = open + 0.5 s neutral motion pause |

---

## 2. Critical Native C++ Patches (Apply Before Building `libfranka` / Deoxys)

Two upstream C++ defects affect **Franka Research 3 (URDF v2.1)** under `libfranka 0.18.0` + Deoxys:

1. **`patches/libfranka_fr3_link8_jacobian.patch`** (apply from standalone `libfranka/` checkout root):
   ```bash
   git -C /path/to/libfranka apply /path/to/SenseTwin/docs/real_world/patches/libfranka_fr3_link8_jacobian.patch
   ```
   - FR3 v2.1 URDFs contain an accelerometer branch after `fr3_link8`, causing `pinocchio_model_.frames.back()` to select a base sensor instead of the flange (`zeroJacobian == 0`).
   - Resolves `link8` / `fr3_link8` / `panda_link8` explicitly and fails closed on ambiguous URDFs.

2. **`patches/deoxys_franka_safety_and_osc.patch`** (apply from `deoxys_control/deoxys/` directory):
   ```bash
   git -C /path/to/deoxys_control/deoxys apply /path/to/SenseTwin/docs/real_world/patches/deoxys_franka_safety_and_osc.patch
   ```
   - Removes Deoxys's `100 N / 100 Nm` collision threshold override (preserving nominal `10..20 N` limits).
   - Removes `robot.automaticErrorRecovery()` and latches `franka::Exception` faults with exit code `2` until inspected in Desk.
   - Validates `model.pose(kEndEffector)` against `init_state.O_T_EE` (`< 1 mm`) and non-zero EE Jacobian before enabling motion.
   - Uses official FR3 joint limits by default (`SENSETWIN_ROBOT_MODEL=panda` selects Panda limits), initializes OSC nullspace posture `static_q_task_` from measured `robot_state.q` via `nullspace_initialized_`, and resets `Kp` off-diagonals cleanly across restarts.

---

## 3. Zero-Motion Read-Only Preflight (`--doctor`)

Always run `--doctor` before enabling motion. It performs **zero actuation**, opens no ZMQ command sockets (`5555`/`5557`), and never opens `/dev/ttyUSB0` or active RealSense streams:

```bash
export SENSETWIN_DEOXYS_ROOT=/path/to/deoxys_control/deoxys

# Strict live preflight (exits non-zero if FCI is down/frozen, USB serial is busy, or camera serial is missing):
python scripts/deploy_real.py \
  --doctor \
  --hardware-config configs/real_world/franka_fr3_fudan.yaml

# Static host inventory audit when franka-interface is intentionally stopped:
python scripts/deploy_real.py \
  --doctor --offline \
  --hardware-config configs/real_world/franka_fr3_fudan.yaml
```

Pay particular attention to `zmq_arm_telemetry`:
- If Desk was switched to Teach / Programming mode and not returned to **FCI**, ZMQ packets may continue arriving with a **frozen timestamp**. Both `SourceFreshnessTracker` and live `--doctor` detect and block execution automatically.

---

## 4. Closed-Loop Policy Deployment (`joint` & Cartesian `ee`)

`RealWorldPolicyRunner` and `scripts/deploy_real.py` validate policy embodiment/dimensions **before** opening hardware and support joint-space (`space="joint"`, `representation="absolute"`), local Cartesian (`space="ee"`, `representation="absolute"`), and remote Cartesian delta (`space="ee"`, `representation="delta"`, e.g. Pi0.5):

```bash
# 1) Offline loopback dry-run (no hardware required)
python scripts/deploy_real.py \
  --policy-config configs/policies/pi05_vision_delta_eef.yaml \
  --embodiment franka \
  --dry-run

# 2) Live 30 Hz closed-loop execution on Franka FR3
python scripts/deploy_real.py \
  --checkpoint outputs/policies/<run>/checkpoint.pt \
  --hardware-config configs/real_world/franka_fr3_fudan.yaml \
  --chunk-execute-steps 8 \
  --steps 300 \
  --device cuda:0
```

### Built-in Runtime Safety Guards
- **Model-aware single-step joint clamp**: Intersects `[q_measured - 0.08, q_measured + 0.08]` with official FR3 (`q6 in [0.5445, 4.5169]`) or Panda joint limits in one step and faults cleanly if out of envelope (never snapping across limits).
- **Tracking-error E-stop**: Aborts immediately via target-free `terminate_motion()` if `max(|q_measured - q_ref|) > 0.15` rad or telemetry goes stale.
- **Gripper isolation (`has_gripper=False`)**: `DeoxysFrankaArm` owns `deoxys_zmq` `5557/5558` independently so `FrankaInterface.control()` and `stop_motion(hold=True)` never emit Deoxys's implicit 80 mm gripper-open command.
- **Live-anchored Cartesian AABB**: `send_cartesian_delta` bounds per-step deltas (`0.03 m`, `0.15 rad`) directly around live `current_pos_m` inside `workspace_low_m..workspace_high_m` so releasing the stick immediately commands zero motion.

---

## 5. SpaceMouse Teleoperation Collection & ChArUco Hand-Eye Calibration

```bash
# Record 30 Hz synchronized multisensory demonstrations directly into scripts/train.py HDF5 format
# (--action-space joint or --action-space ee; pass --mark-success when an episode succeeds):
python scripts/collect_real.py \
  --hardware-config configs/real_world/franka_fr3_fudan.yaml \
  --task-id real_franka_teleop \
  --action-space joint \
  --out outputs/real_demos/real_franka_teleop_episodes.h5 \
  --episodes 10 \
  --max-steps 300 \
  --mark-success

# Re-solve eye-to-hand (fixed -> T_cam2base) or eye-in-hand (wrist -> T_cam2flange) ChArUco extrinsics:
python scripts/calibrate_handeye.py \
  --mode wrist \
  --wrist-frame flange \
  --poses-json outputs/handeye/handeye_collect_wrist.json \
  --out-dir assets/franka_fr3/handeye
```
