# SenseTwin Five-Layer Architecture

`sensetwin/` is organized into five clean domain layers with unidirectional dependencies:

1. **`sensetwin.sim`** (`deps/`, `runtime/`, `logger/`):
   Owns Isaac Lab & cuRobo provisioning, **Newton 1.6** Featherstone rigid-body + **VBD tetrahedral soft-body** coupling (`newton_reaction.py`), multi-physics solvers (cloth, MPM/PBD deformables, fluids, granular media), USD conversion, and batched GPU rollout execution.
2. **`sensetwin.robots`**:
   Owns calibrated digital-twin manipulators across **Franka** (`franka_robotiq_gelsight`, `franka_robotiq_xense`, `franka_panda`), **Flexiv** (`flexiv_rizon4_gelsight`, `flexiv_rizon4_xense`), and **Bimanual ALOHA 2** (`aloha_vx300s_gelsight`, `aloha_vx300s_xense`, `aloha_vx300s`), forward/inverse kinematics, cuRobo motion planning, and `.usdc` assembly builders.
3. **`sensetwin.sensors`** (`vision/`, `geometry/`, `tactile/`, `audio/`):
   Owns multi-lens 2D camera optics (`perspective`, `fisheye_equidistant`, `fisheye_equisolid`, `fisheye_stereographic`, `panoramic`, `orthographic`), simulated Intel RealSense stereo IR depth (`D435i` / `D405`), workspace-cropped fused 3D point clouds & `10 mm` / `8 mm` voxel grids, VBD elastomer pads + GPU-Taxim optical tactile rendering (`GelSight Mini` & `XenseWS`), and real-time physics-driven contact audio.
4. **`sensetwin.envs`** (incl. `sim2real_bench/` + `controllers/`):
   Owns **SenseTwin-Bench** (26 tasks across **Geometric**, **Tactile**, **Acoustic**, and **Omni-Modal** tracks) as well as parallel-batched `SenseTwin-*-v0` skill environments and demonstration controllers.
5. **`sensetwin.learning`** (`policies/`, `recording/`, `export/`, `visualization/`):
   Owns step-aligned `EpisodeRecorder`, HDF5 / Zarr / LeRobot dataset writers, multimodal encoders (ResNet, ViT, PointNet, Tactile CNN, Audio Mel), all five policy families (**ACT**, **DP**, **DP3**, **ODE-Policy**, **VLA / WAM**), and `real_world/` Sim-to-Real deployment runners.
