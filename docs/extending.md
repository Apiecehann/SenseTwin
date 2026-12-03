# Adding Custom Tasks, Robots & Policies

## 1. Adding a Custom `SenseTwin-Bench` or Batched Task

To add a new manipulation benchmark task under `sensetwin/envs/sim2real_bench/`:

1. Build or load rigid/articulated USD assets with `MeshAsset` in `sensetwin/envs/sim2real_bench/mesh_kit.py`.
2. Define a `BenchTaskDef` specifying `task_id`, `modality` (`"3d" | "tactile" | "audio" | "omni"`), `robot_mode` (`"franka_robotiq"` or `"aloha_bimanual"`), `build_entities`, `controller_factory`, `check_success`, and `TaskAudioMeta`.
3. Register the task in the corresponding track module (`tasks_3d.py`, `tasks_tactile.py`, `tasks_audio.py`, or `tasks_omni.py`) — it immediately becomes available in `scripts/bench.py --list`, `run`, and `collect`.

For parallel-batched Gym environments (`SenseTwin-*-v0`), subclass `ManipulationTaskCfg` in `sensetwin/envs/` and register the environment entry in `sensetwin/envs/registry.py`.

---

## 2. Registering a New Robot Embodiment

Robot profiles live in `sensetwin/robots/profiles.py`:

1. Provide a `RobotProfile` with joint names, default ready poses, end-effector link frame, and `ArticulationCfg` builder.
2. To equip **GelSight Mini** or **XenseWS** finger pads, compose the gripper USD via `sensetwin/robots/tactile_grippers.py` and add the profile key (e.g. `flexiv_rizon4_xense`) to `ROBOT_PROFILES`.
3. For real-hardware execution, implement the lightweight arm interface (`read_joint_state`, `send_joint_target`) in `real_world/robots.py`.

---

## 3. Adding a Multimodal Policy Architecture

Local policy families live in `sensetwin/learning/policies/` and are registered in `sensetwin/learning/policies/registry.py` (`act`, `dp`, `dp3`, `ode`, `vla_wam`). Pi0.5 is registered separately as a remote model (`pi05`).

1. Implement a `torch.nn.Module` exposing `compute_loss(batch)` during training and `predict_action(obs)` during closed-loop rollout.
2. Register the builder under a new `arch` key in `POLICY_REGISTRY` (`sensetwin/learning/policies/registry.py`).
3. Create a YAML preset in `configs/policies/` selecting any subset of visual (`scene`, `wrist`), 3D (`pointcloud_fused`), tactile (`pad_left`, `pad_right`), force (`jaw_6d`), and acoustic (`audio:mic`) encoders.

The model still answers one `(batch, M, action_dim)` chunk in environment units. `ModelController` owns observation preparation and inference, while `ActionPrefixExecutor` executes the first `N` steps of that chunk. A new policy does not implement execution logic; it only declares its prediction horizon through the existing `chunk_size` configuration.

For a served model, implement the same `act`/`reset` contract in a policy adapter and add its builder to `REMOTE_MODEL_BUILDERS`; do not add it to the locally trainable `MODEL_BUILDERS` unless this repository owns its weights and training loop. The Pi0.5 example in [`learning/policies/README.md`](learning/policies/README.md) shows the OpenPI websocket boundary and its concurrency rules.
