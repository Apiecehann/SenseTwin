# SenseTwin Five-Layer Architecture

`sensetwin/` is organized into five clean domain layers with unidirectional dependencies:

1. **`sensetwin.sim`** (`deps/`, `runtime/`, `logger/`):
   Owns Isaac Lab & cuRobo provisioning, **Newton 1.6** Featherstone rigid-body + **VBD tetrahedral soft-body** coupling (`newton_reaction.py`), USD model conversion, and batched GPU rollout execution.
2. **`sensetwin.robots`**:
   Owns calibrated digital-twin manipulators (`franka_robotiq_gelsight`, `franka_robotiq_xense`, `aloha_vx300s_gelsight`, `franka_panda`), forward/inverse kinematics, cuRobo motion planning, and composite `.usdc` assembly builders.
3. **`sensetwin.sensors`** (`vision/`, `geometry/`, `tactile/`, `audio/`):
   Owns RealSense RGB-D cameras & lens models, metric multi-view fused 3D point clouds & voxel grids, VBD elastomer pads + GPU-Taxim photometric tactile rendering, 6D jaw wrenches, and causal contact audio.
4. **`sensetwin.envs`** (+ `controllers/`):
   Owns the registered `SenseTwin-*-v0` manipulation environments, MDP observation/termination terms, and scripted/IK demonstration experts.
5. **`sensetwin.learning`** (`policies/`, `recording/`, `export/`, `visualization/`):
   Owns step-aligned `EpisodeRecorder`, HDF5/Zarr/LeRobot dataset writers, multimodal encoders (ResNet, ViT, PointNet, Tactile CNN, Audio Mel), **ACT** & **Diffusion Policy** architectures, and multi-panel video compositors.
