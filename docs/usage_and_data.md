# Usage, Python API & Dataset Schema

## 1. Python Environment API

```python
import torch
from sensetwin.envs.registry import load_cfg, load_env, register_all
from sensetwin.envs.sensed import read_sensed, sensed_specs
from sensetwin.sensors.presets import lab_real2sim_entries

register_all()

task_id = "SenseTwin-CubePlate-v0"
cfg = load_cfg(task_id)()
cfg.scene.num_envs = 4
cfg.sim.render_interval = cfg.decimation
cfg.robot = "franka_robotiq_gelsight"       # or "franka_robotiq_xense", "aloha_vx300s_gelsight"
cfg.scenery = ""                            # use "lab-real2sim" when renderer="ovrtx"
cfg.sensors.renderer = "newton_warp"
cfg.sensors.entries = lab_real2sim_entries(
    robot=cfg.robot,
    renderer="newton_warp",
    width=160,
    height=120,
    include_second_scene=False,
)

env = load_env(task_id)(cfg=cfg)
obs, info = env.reset()

actions = torch.zeros((cfg.scene.num_envs, env.action_manager.total_action_dim), device=env.device)
obs, reward, terminated, truncated, info = env.step(actions)
specs = sensed_specs(env, modalities=("rgb", "depth"))
streams = read_sensed(env, specs)
env.close()
```

---

## 2. `SenseTwin-Bench`, `SenseTwin-SonicBench` & Scaling Law CLI

```bash
# 1. SenseTwin-Bench (26 manipulation tasks across Geometric, Tactile, Acoustic, Omni-Modal tracks)
.venv/bin/python scripts/bench.py --list
PXR_WORK_THREAD_LIMIT=1 .venv/bin/python scripts/bench.py run omni_01_scarlett_xlr --tactile-type xense

# 2. SenseTwin-SonicBench (91 physical-acoustic scenes / 348 variants across P1-P7)
.venv/bin/python scripts/bench.py --suite sonic --list
.venv/bin/python scripts/bench.py --suite sonic synth P1/01_tap --out-dir outputs/sonic_tap
.venv/bin/python scripts/bench.py --suite sonic eval --out-dir outputs/sonic_bench

# 3. Observation Scaling Law & Multimodal Encoder Probing (`--embeddings` or episode-split `--dataset` baseline)
.venv/bin/python scripts/eval_scaling.py --self-test --out outputs/scaling_selftest
.venv/bin/python scripts/eval_scaling.py --dataset outputs/cubeplate_gelsight/dataset/franka_robotiq_gelsight.h5 --out outputs/scaling_report

# 4. Download ready-to-train HDF5 datasets, 26-task rollouts & 348 SonicBench videos from Hugging Face
uvx --from huggingface_hub hf download Apiecehann/SenseTwin --repo-type dataset \
  --include "demonstrations_h5/*" --include "sensetwin_bench_26/*" --include "sonic_bench_91/*" \
  --local-dir outputs/hf_data
```

---

## 3. CLI Collection Recipes & Flags (`scripts/collect.py`)

The resolved sensor block is part of dataset provenance, not a second training schema. Collection writes it into the dataset manifest's `source.sensor_config`; training copies that source into the checkpoint provenance; evaluation restores the block before constructing the environment. The existing `spec_hash` remains the final compatibility check.

```mermaid
flowchart LR
    FLAGS["collect CLI + task defaults"] --> CFG["Resolved SensorsCfg"]
    CFG --> SOURCE["Dataset source<br/>sensor_config"]
    SOURCE --> CHECKPOINT["Checkpoint provenance"]
    CHECKPOINT --> EVAL["eval environment"]
    EVAL --> HASH{"spec_hash matches?"}
    HASH -->|yes| RUN["closed-loop rollout"]
    HASH -->|no| REFUSE["refuse mismatched task"]
```

Local checkpoint evaluation therefore does not reconstruct cameras from a second set of CLI defaults. `--width`, `--height`, modality toggles, tactile settings, and audio settings are still available, and their defaults now match collection, but recorded provenance takes precedence. Remote Pi0.5 evaluation has no collection provenance and uses the explicit evaluation scene flags.

```bash
# High-res raytraced showcase + .ply 3D point clouds/voxels + 3D video + causal contact audio
PXR_WORK_THREAD_LIMIT=1 .venv/bin/python scripts/collect.py \
  --task SenseTwin-CubePlate-v0 \
  --robot franka_robotiq_gelsight \
  --renderer ovrtx --width 480 --height 360 \
  --tactile-width 320 --tactile-height 240 \
  --depth-profile realsense_completed \
  --episodes 1 --max-steps 280 \
  --save-3d-video \
  --out outputs/cubeplate_full_showcase
```

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--task` | `SenseTwin-PegInsert-v0` | Registered task ID (`--list-tasks` to inspect all 44 environments and `[max_num_envs=1]` markers). |
| `--controller` | `auto` | `auto` selects each task's dedicated scripted expert & horizon (e.g. `peg_scripted` @ `1350` steps). |
| `--robot` | `franka_robotiq_gelsight` | `franka_robotiq_gelsight`, `franka_robotiq_xense`, `aloha_vx300s_gelsight`, `aloha_vx300s_xense`, `aloha_vx300s`, `franka_panda`. |
| `--renderer {ovrtx,newton_warp}` | `ovrtx` | `newton_warp` for fast batched collection; `ovrtx` for path-traced PBR lighting. |
| `--num-envs` / `--episodes` | `1` / `1` | Parallel GPU environments per wave (`1` for single-instance deformable/fluid Sonic envs) and total episodes. |
| `--only-success` | `False` | Keep only successful trajectories; exits non-zero (`1`) if the requested count is unmet. |
| `--width`, `--height` | `400`, `300` | Scene & wrist RGB-D camera resolution `[px]`. |
| `--tactile-width`, `--tactile-height` | `160`, `120` | Tactile resolution (auto-adapts to `120x210` for XenseWS at default). |
| `--depth-profile` | `clean` | `clean` (metric GT), `realsense` (raw D435i/D405 stereo noise), or `realsense_completed`. |
| `--no-tactile` / `--no-audio` | `False` | Disable optical tactile pads or causal audio stream for ablations. |
| `--fps-points` | `1024` | Fixed point count `N` per frame in exported `(T, N, 6)` point clouds. |
| `--export-dense-voxel-h5` | `False` | Also embed dense `(T, Vx, Vy, Vz, 4)` occupancy+RGB voxel grids in HDF5. |
| `--save-3d-video` / `--dub-audio` | `False` | Render 3D PointCloud+Voxel MP4; `--dub-audio` invokes optional external `WORLDSONUS_ROOT` neural Foley. |

The same sensor flags are accepted by local checkpoint evaluation. If a checkpoint was produced before `source.sensor_config` existed, evaluation falls back to those flags; use the values recorded by the collection run.

---

## 4. HDF5 Dataset Schema (`<out>/dataset/<robot>.h5`)

```text
<robot>.h5
├── attrs["manifest"]                                    # JSON: task_id, robot, spec_hash, 30 Hz rate
└── episode_0000/                                        # One group per demonstration
    ├── attrs["meta"]                                    # JSON: index, task, length T, success flag
    ├── observation.state                                # (T, D_state)     float32 — joint pos/vel, gripper
    ├── action                                           # (T, D_act)       float32 — resolved joint/gripper target
    ├── timestamp                                        # (T,)             float64 — simulation time [s]
    ├── observation.images.scene                         # (T, H, W, 3)     uint8   — RealSense D435i RGB
    ├── observation.images.wrist                         # (T, H, W, 3)     uint8   — RealSense D405 wrist RGB
    └── observation.sensors/
        ├── pointcloud_fused:workspace/values            # (T, N, 6)        float32 — metric XYZ [m] + RGB [0, 1]
        ├── tactile:pad_left/values                      # (T, Ht, Wt, 3)   uint8   — Left GelSight / XenseWS RGB
        ├── tactile:pad_right/values                     # (T, Ht, Wt, 3)   uint8   — Right GelSight / XenseWS RGB
        ├── force:jaw_6d/values                          # (T, 6)           float32 — 6D jaw contact wrench [N]
        └── audio:mic/values                             # (T, 64, F, 1)    float32 — Causal 64-bin Log-Mel
```

```python
import json, h5py

with h5py.File("outputs/cubeplate_gelsight/dataset/franka_robotiq_gelsight.h5", "r") as f:
    manifest = json.loads(f.attrs["manifest"])
    ep = f["episode_0000"]
    state = ep["observation.state"][:]
    action = ep["action"][:]
    scene_rgb = ep["observation.images.scene"][:]
    pc_xyzrgb = ep["observation.sensors/pointcloud_fused:workspace/values"][:]
    tac_left = ep["observation.sensors/tactile:pad_left/values"][:]
```

`tactile:<pad>` is the formal visuo-tactile observation on both simulation and real hardware. `tactile_depth:<pad>` remains part of the simulation dataset for compatibility and diagnostics, but real hardware does not produce it. Simulation derives RGB and depth from one `SimTactileRead`, so enabling both streams never runs the tactile render twice for a control step.

---

## 5. Multimodal Policy YAML Configs (`configs/policies/`)

| Config File | Modalities & Head |
| :--- | :--- |
| `configs/policies/state_act.yaml` | Proprioceptive state MLP + ACT |
| `configs/policies/vision_act.yaml` | Multi-view RGB (`scene` + `wrist`) + ACT |
| `configs/policies/vision_3d_act.yaml` | Multi-view RGB + `pointnet` (`(N, 6)` XYZRGB) + ACT |
| `configs/policies/visuo_tactile_act.yaml` | Multi-view RGB + dual `tactile_cnn` (`pad_left`, `pad_right`) + ACT |
| `configs/policies/full_multisensory_act.yaml` | RGB + `pointnet` + `tactile_cnn` + `audio_mel` + ACT |
| `configs/policies/diffusion_unet.yaml` | 1D U-Net / Transformer Diffusion Policy |
| `configs/policies/dp3_pointcloud.yaml` | Fused 3D Point Cloud (`(N, 6)` XYZRGB) + 3D Diffusion Policy (`DP3`) |
| `configs/policies/multimodal_ode.yaml` | Continuous-time Multimodal Flow / `ODE-Policy` across vision, 3D (`pointnet`), touch (`tactile_cnn`) & audio (`audio_mel`) |
| `configs/policies/vla_wam_multirate.yaml` | Multi-rate Vision-Language-Action / World-Action Model (`VLA / WAM`) |
| `configs/policies/pi05_vision.yaml` | Remote OpenPI Pi0.5, scene + wrist RGB, 8D absolute-joint actions |
| `configs/policies/pi05_vision_delta_eef.yaml` | Remote OpenPI Pi0.5, scene + wrist RGB, 7D delta-EEF actions with 8D EEF state |

Pi0.5 is evaluated and deployed but is not trained by `scripts/train.py`. Start an OpenPI server with a matching Pi0.5 checkpoint, then pass the client preset to evaluation or deployment:

```bash
.venv/bin/python scripts/eval.py \
  --policy-config configs/policies/pi05_vision.yaml \
  --task SenseTwin-PegInsert-v0 --num-envs 4 --episodes 8

.venv/bin/python scripts/deploy_real.py \
  --policy-config configs/policies/pi05_vision.yaml \
  --embodiment franka --dry-run
```

The first two camera names in `sensors.cameras` map to OpenPI's base and wrist image slots. The config defaults to `127.0.0.1:8000`, up to four concurrent websocket clients, and a 20-step action horizon. Override the endpoint with `--openpi-host`, `--openpi-port`, and the prompt with `--prompt`; set `OPENPI_API_KEY` when the server requires authentication. `relative_joint` and `delta_joint` use an 8D joint state/action contract and are decoded against the inference-time joint state. `delta_eef` uses a 7D delta action and either an 8D quaternion or 10D rot6d EEF state. Evaluation supports all four modes. Real-world dry-run supports the joint modes and refuses `delta_eef` before connecting.

The declaration is extracted from OpenTacBench's `pi05_insert_usb_sim_abs_joint_vision_lora` entry: `pi05=True`, `action_horizon=20`, `discrete_state_input=False`, `paligemma_variant="gemma_2b_lora"`, and `action_expert_variant="gemma_300m_lora"`. OpenPI must own the matching weights and normalization statistics; SenseTwin remains the websocket client. For OpenTacBench's five-step replanning cadence, pass `--chunk-execute-steps 5` instead of the default `ceil(20 / 2)`.

### Action-Chunk Execution

A policy predicts `M = chunk_size` actions from one observation. Execution is a separate runtime policy: `ActionPrefixExecutor` executes the first `N` actions and then asks the model for a new chunk. The default is `N = ceil(M / 2)`, so a 16-step prediction executes 8 steps and a 20-step prediction executes 10. Passing `N = M` recovers complete open-loop replay; `N = 1` replans at every control step.

`--chunk-execute-steps N` sets the execution horizon in `scripts/eval.py`, `scripts/run_task.py`, and `scripts/deploy_real.py`. It must be positive and no larger than the checkpoint's prediction horizon. Each run records both horizons and `action_prefix` in its policy or evaluation summary. `M` remains a model and training property, while `N` is a runtime choice.
