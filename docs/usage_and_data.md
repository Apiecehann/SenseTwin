# Usage, Python API & Dataset Schema

If you came from the paper: one `env` you drive with `step()`, one `collect` command that writes an HDF5/Zarr archive, and one preset per modality combination. Everything below is meant to be skimmed; the linked module docs carry the contracts. (LeRobot is an export of a `run_task` recording, not a `collect` output.)

## A task as a Python environment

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
cfg.robot = "franka_robotiq_gelsight"
cfg.scenery = ""                             # "lab-real2sim" when renderer="ovrtx"
cfg.sensors.renderer = "newton_warp"
cfg.sensors.entries = lab_real2sim_entries(
    robot=cfg.robot, renderer="newton_warp", width=160, height=120,
    include_second_scene=False,
)

env = load_env(task_id)(cfg=cfg)
obs, info = env.reset()
actions = torch.zeros((cfg.scene.num_envs, env.action_manager.total_action_dim))
obs, reward, terminated, truncated, info = env.step(actions)

specs = sensed_specs(env, modalities=("rgb", "depth"))
streams = read_sensed(env, specs)
env.close()
```

The task config states the robot and the scene; the sensor entries state what to observe; `sensed_specs`/`read_sensed` is the modality read surface. Which sensors a run actually carries is a separate role file — see the [sensors module](sensors/README.md).

## Three commands

```bash
# 26 manipulation tasks and 91 acoustic scenes
python scripts/bench.py --list
python scripts/bench.py --suite sonic --list
python scripts/bench.py run omni_01_scarlett_xlr --tactile-type xense
python scripts/bench.py --suite sonic synth P1/01_tap --out-dir outputs/sonic_tap

# Collect one showcase episode with RTX optics, point clouds, voxels and audio
PXR_WORK_THREAD_LIMIT=1 python scripts/collect.py \
  --task SenseTwin-CubePlate-v0 --robot franka_robotiq_gelsight \
  --renderer ovrtx --width 480 --height 360 --tactile-width 320 --tactile-height 240 \
  --depth-profile realsense_completed --episodes 1 --max-steps 280 \
  --save-3d-video --out outputs/cubeplate_full_showcase

# Representation measurements over that dataset
python scripts/eval_scaling.py --dataset outputs/cubeplate_full_showcase/dataset/franka_robotiq_gelsight.h5

# Sonic Collide same-run physical audio render
python scripts/collect.py \
  --task SenseTwin-Sonic-Collide-v0 --audio-renderer pbr \
  --episodes 1 --out outputs/sonic_collide_pbr
```

The PBR run writes `audio/audio_observation.npz` and `audio/automatic_contacts.npz` for episode 0 before reset, then `audio/rendered.wav` and `video_pbr.mp4` after environment close. These are sidecar/render products; the dataset and HDF5 online audio remain causal Log-Mel. PBR collection currently supports only `SenseTwin-Sonic-Collide-v0`, cannot be combined with `--dub-audio`, and is invalid with `--no-audio`.

`summary.json` adds the PBR diagnostics under `audio.render`: encoded-WAV per-channel/full peak and dBFS, full and 25 ms gated RMS, gated duration/fraction, event timing, and the separate captured/resampled/modal energy and allowance-utilization fields. Ordinary collection accepts silence. Use `python scripts/benchmark_sonic_collide.py --render` for the separate `sensetwin.sonic_collide_benchmark.v6` physical-acceptance report; loudness and active-friction RMS/peak are informational, while continuity/silence and physical evidence remain hard gates. Its formal duration-bounded entry adds `--bounded-render-seconds N` and repeats the fixed artifacts through both apply and render.

Ready-made archives, the 26-task rollouts and the 348 SonicBench videos are on Hugging Face (`Apiecehann/SenseTwin`). The full flag surface, its defaults and the precedence between flags and recorded provenance are in the [CLI reference](runtime/cli.md).

## The dataset at a glance

| Key | Shape | Meaning |
|---|---|---|
| `observation.state` | `(T, D_state)` | arm joint positions, measured gripper joints and task observation blocks |
| `action` | `(T, D_action)` | resolved joint / gripper target |
| `timestamp` | `(T,)` | simulation time in seconds |
| `observation.images.scene` / `.wrist` | `(T, H, W, 3)` | scene and wrist RGB |
| `observation.sensors/pointcloud_fused:workspace` | `(T, N, 6)` | fused point cloud, `XYZ` in metres + `RGB` |
| `observation.sensors/tactile:pad_left` / `:pad_right` | `(T, Ht, Wt, 3)` | optical tactile RGB per pad |
| `observation.sensors/force:jaw_6d` | `(T, 6)` | left and right 3D jaw contact forces in newtons |
| `observation.sensors/audio:mic` | `(T, 64, F, 1)` | causal 64-bin Log-Mel patch |

Each sensor group also carries a per-sample `timing`, a `pose` where the sensor has one, and a `spec` attribute that names the group, its source, dtype and shape. `tactile_depth:<pad>` is simulation-only. The layout rule, the one-image-one-place invariant and the reader interface are in the [archive schema](learning/recording/schema.md).

## Policy presets at a glance

| Preset | Reads |
|---|---|
| `state_act` | proprioceptive state |
| `vision_act` | scene + wrist RGB |
| `vision_3d_act` | RGB + fused point cloud |
| `visuo_tactile_act` | RGB + both pads |
| `full_multisensory_act` | RGB + point cloud + both pads + audio |
| `dp3_pointcloud` | fused point cloud, DDIM `10` |
| `multimodal_ode` | all four modalities, `16`-step chunks |
| `vla_wam_multirate` | slow trunk + fast head over all four |
| `pi05_vision` / `pi05_vision_delta_eef` | scene + wrist RGB, served by an external OpenPI server |

`scripts/train.py` trains the local families; Pi0.5 is evaluation and deployment only. The full preset list, the encoder naming contract and the chunk-execution knob are in [policy presets](learning/policies/configs.md).

## Further reading

- [CLI reference](runtime/cli.md) — entry points, flag groups, provenance precedence.
- [Archive schema](learning/recording/schema.md) — what a run writes and how it reads back.
- [Policy presets](learning/policies/configs.md) — the shipped configurations.
- [Environments](envs/README.md) — task contracts and scene assembly.
- [Sensors](sensors/README.md) — camera, geometry, tactile and audio tiers.
