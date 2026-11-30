# Real-World Deployment & Sim-to-Real Alignment (`real_world/`)

This package provides the hardware interface protocols and observation alignment layer for deploying policies trained in **SenseTwin** directly onto physical robot rigs (e.g., **Franka Research 3 + Robotiq 2F-85 + RealSense D435i/D405 + Dual GelSight Mini / OpenViTac XenseWS** or **ALOHA 2**).

## Module Overview

- [`specs.py`](specs.py) 鈥?Canonical `RealObservationFrame`, `CameraCalibration`, and `RealActionCommand` dataclasses.
- [`interfaces.py`](interfaces.py) 鈥?Lightweight `Protocol` definitions (`RealRobotArm`, `RealRGBDCamera`, `RealTactileSensor`) for wrapping ROS 2, `franky`, `pyrealsense2`, or GelSight/Xense camera streams.
- [`aligner.py`](aligner.py) 鈥?`SenseTwinObservationAligner`: reuses `sensetwin.sensors.geometry` and tracked `assets/franka_fr3/handeye/` extrinsics so real multi-view RGB-D point clouds (`(1024, 6)` XYZRGB), workspace bounds, and tactile image resolutions match `scripts/collect.py` identically.
- [`deploy.py`](deploy.py) 鈥?`RealWorldPolicyRunner`: 30 Hz temporal action-chunking execution loop loading checkpoints produced by `scripts/train.py`.
