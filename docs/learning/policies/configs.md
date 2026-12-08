# Policy Presets

One-sentence responsibility: state which configuration files ship, what modality set each one exercises, and how a preset's names become a model's inputs.

A preset is a *study's* statement, like the task config and the sensor file: which modalities, which encoder for each, and which head. It is not a checkpoint, and it is not a training run. The local families (ACT, DP, DP3, ODE, VLA/WAM) are training inputs; the Pi0.5 files are evaluation and deployment inputs. They are not interchangeable audiences.

```mermaid
flowchart LR
  YAML["configs/policies/*.yaml"] --> MODEL["model: the head class"]
  YAML --> CAM["sensors.cameras — the image input axis"]
  YAML --> ENC["sensors.encoders — group + source + name"]
  ENC --> REG["encoder registry — pointnet, tactile_cnn, audio_mel, timm"]
  MODEL --> HEAD["action head — ACT, DP, DP3, ODE, VLA/WAM, or none for a served model"]
  HEAD --> CHUNK["M control steps per prediction"]
  CHUNK --> EXEC["ActionPrefixExecutor — N executed"]
```

## The shipped presets

| File | Head | Modalities exercised |
|---|---|---|
| `state_act.yaml` | ACT | proprioceptive state only |
| `vision_act.yaml` | ACT | multi-view RGB (`scene`, `wrist`) |
| `vision_3d_act.yaml` | ACT | multi-view RGB + fused point cloud (`pointnet`, `(N, 6)`) |
| `visuo_tactile_act.yaml` | ACT | multi-view RGB + both pads (`tactile_cnn`) |
| `full_multisensory_act.yaml` | ACT | RGB + point cloud + both pads + audio mel |
| `diffusion_unet.yaml` | Diffusion Policy | the published convolutional U-Net; cameras are commented out, so it trains a state-only model until a study uncomments them |
| `dp3_pointcloud.yaml` | DP3 | fused point cloud only, `10`-step DDIM inference |
| `multimodal_ode.yaml` | ODE-Policy | RGB + point cloud + both pads + audio, `16`-step chunks |
| `vla_wam_multirate.yaml` | VLA / WAM | slow semantic trunk + fast action head over RGB, 3D, tactile and audio |
| `pi05_vision.yaml` | Pi0.5 (served) | scene + wrist RGB, 8D absolute-joint actions |
| `pi05_vision_delta_eef.yaml` | Pi0.5 (served) | scene + wrist RGB, 7D delta-EEF actions with an 8D or 10D EEF state |

## How a preset names its inputs

`model:` names the class every other key is a field of, so a preset cannot carry a key its head does not have. `sensors.cameras` is the model's own image axis — order is the order the policy reads them in, and Pi0.5 reads exactly two, `base` then `wrist`. `sensors.encoders` is a list of rows, each naming a recording group, the source inside it, and the encoder to run over it:

| Row | Group | Source | Encoder |
|---|---|---|---|
| fused geometry | `pointcloud_fused` | `workspace` | `pointnet`, `in_chans: 6` |
| left pad | `tactile` | `pad_left` | `tactile_cnn` |
| right pad | `tactile` | `pad_right` | `tactile_cnn` |
| contact audio | `audio` | `mic` | `audio_mel` |

The triple is resolved against the sensors the run actually recorded, so a preset that names a group a dataset does not carry fails when the model is built rather than training on zeros.

## Trained locally versus served

ACT, DP, DP3, ODE and VLA/WAM presets are checkpoint families that `scripts/train.py` trains. Pi0.5 is not: its weights, normalization statistics and training belong to an external OpenPI server, and SenseTwin is the websocket client. `scripts/train.py --model pi05` exits with a message pointing at `--policy-config`, which is how evaluation and deployment select it. The full remote contract — pool size, validation, the four action modes — is in [the policies module](README.md).

## The execution knob

A policy predicts `M = chunk_size` actions per observation; runtime decides how many are executed as `N`. The default is `N = ceil(M / 2)`, so a `20`-step prediction executes `10`. `--chunk-execute-steps` sets `N` on `scripts/eval.py`, `scripts/run_task.py` and `scripts/deploy_real.py`; it must be positive and no larger than the checkpoint's horizon. Evaluation records both numbers plus its `action_prefix` policy label; `run_task` and deployment record the two numbers, not `action_prefix`. `M` is a model property, `N` is a runtime choice — which is why they are two knobs and not one.

## Failure modes

A preset that names a sensor group the recording lacks fails at model build. `--chunk-execute-steps` larger than the checkpoint's horizon is refused. `scripts/train.py --model pi05` exits with a message instead of fabricating a local path. `delta_eef` is refused by real-world deployment before a connection is opened, because the physical arm contract has no Cartesian-delta command.
