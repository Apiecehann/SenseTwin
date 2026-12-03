# Real-World Deployment & Sim-to-Real Alignment (`real_world/`)

This package bridges physical robot hardware (e.g., **Franka Research 3 + Robotiq 2F-85 + RealSense D435i/D405 + Dual GelSight Mini / OpenViTac XenseWS** or **ALOHA 2**) with trained **SenseTwin** policies.

## Module Overview

- [`specs.py`](specs.py) — Canonical `RealObservationFrame`, `CameraCalibration`, and `RealActionCommand` dataclasses.
- [`interfaces.py`](interfaces.py) — Lightweight `Protocol` definitions (`RealRobotArm`, `RealRGBDCamera`, `RealTactileSensor`) for wrapping ROS 2, `franky`, `pyrealsense2`, or GelSight/Xense camera streams.
- [`aligner.py`](aligner.py) — `SenseTwinObservationAligner`: unprojects OpenCV pinhole RGB-D frames using tracked `assets/franka_fr3/handeye/` extrinsics into identical workspace-cropped `(1024, 6)` FPS point clouds and resizes tactile RGB frames.
- [`deploy.py`](deploy.py) — `RealWorldPolicyRunner`: 30 Hz temporal action-chunking closed-loop execution harness.

Real GelSight Mini and XenseWS drivers expose one optical RGB image per pad. Deployment wraps that image in `TactileFrame` exactly once per control cycle; the aligner consumes `frame.rgb` and does not create simulated depth, marker, or metric fields.

## 30 Hz Deployment Example

```python
from real_world import RealWorldPolicyRunner, SenseTwinObservationAligner

aligner = SenseTwinObservationAligner(
    image_size_wh=(160, 120),
    tactile_size_wh=(160, 120),
    fps_points=1024,
)
handeye = aligner.load_franka_handeye_defaults()

runner = RealWorldPolicyRunner(
    checkpoint_path="outputs/policies/<run-dir>/checkpoint.pt",
    arm=my_franka_arm,                                           # implements RealRobotArm
    cameras={"scene": d435i_cam, "wrist": d405_cam},             # implements RealRGBDCamera
    tactile_pads={"pad_left": gs_left, "pad_right": gs_right},   # implements RealTactileSensor
    aligner=aligner,
    hz=30.0,
    execute_steps=8,                                             # first 8 of M predicted steps
)

for _ in range(300):
    action = runner.step_once(calibrations=my_camera_calibrations)
```

The runner predicts `M` actions and executes the first `N`. When `execute_steps` is omitted, `N = ceil(M / 2)`; `N = M` is complete open-loop replay and `N = 1` replans every control step. The command line exposes the same policy as `scripts/deploy_real.py --chunk-execute-steps N`.

The command also accepts a remote Pi0.5 policy file in place of a checkpoint. The dry-run path uses the same observation alignment, concurrent OpenPI request, and action-prefix logic as checkpoint policies:

```bash
.venv/bin/python scripts/deploy_real.py \
  --policy-config configs/policies/pi05_vision.yaml \
  --embodiment franka --dry-run
```

Pi0.5 dry-run executes the 8D `abs_joint`, `relative_joint`, and `delta_joint` contracts. It refuses `delta_eef` before opening the websocket pool because `RealRobotArm` currently exposes joint targets rather than a Cartesian-delta command. The runner closes its websocket pool when execution ends.

Aligned frames are converted into policy observation groups by `policy_inputs.py`; `deploy.py` owns runner construction, chunk execution, and remote-policy shutdown.
