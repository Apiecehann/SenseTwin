# Command-Line Surface

One-sentence responsibility: state which entry point a caller uses, what each one resolves a run into, and where a flag's value loses to a recorded one.

Everything a run does starts here: a script, a task identifier, a robot, and a study's statements. Runtime resolves those into an explicit plan before an environment is built, because a plan that exists only as parsed arguments cannot be checked, logged or reproduced.

```mermaid
flowchart LR
  CLI["script + flags"] --> TASK["task id → typed task config"]
  CLI --> STUDY["sensor / export / policy concern files"]
  TASK --> PLAN["run plan — waves, envs, controller"]
  STUDY --> PLAN
  PLAN --> WARN["static wave checks before building"]
  WARN --> RUN["env lifecycle + control steps"]
  RUN --> REC["recording adapter"]
  RUN --> EXP["dataset export"]
  RUN --> MET["episode metrics and run logs"]
  RUN --> AUD["episode-0 audio sidecars"]
  AUD --> FIN["post-close PBR finalization"]
```

## Entry points

| Script | What it resolves |
|---|---|
| `scripts/collect.py` | Episodes from a scripted controller, plus the requested HDF5/Zarr datasets and media exports. It does not write the `.rrd` recording; `run_task.py` does. |
| `scripts/bench.py` | The two benchmark suites. `--suite manip` runs the 26 manipulation tasks, `--suite sonic` the 91 acoustic scenes; modes are `run`, `collect`, `synth` and `eval`, with `--tactile-type {xense,gelsight,none}` for the manipulation suite. |
| `scripts/eval.py` | A policy against a task, from a local checkpoint or a Pi0.5 policy file. |
| `scripts/run_task.py` | A task with no training loop, for inspection and one-off recording. |
| `scripts/deploy_real.py` | The policy contract against a loopback source; `--dry-run` is the supported path in this checkout, and a non-dry-run request returns `2` until a physical driver is wired. |
| `scripts/train.py` | A local policy family from a finished dataset. It does not train Pi0.5. |
| `scripts/eval_scaling.py` | Representation measurements over a dataset or an embedding archive. |
| `scripts/render_video.py` | A video or a re-projection from a finished recording. |
| `scripts/setup_env.py` | The dependency installer and asset-root reporter; the asset-cache CLI is `sensetwin-assets`. |

The console entry points in `pyproject.toml` (`sensetwin-collect`, `sensetwin-train`, `sensetwin-eval`, `sensetwin-run`, `sensetwin-setup`, `sensetwin-assets`) map to the same scripts, except `sensetwin-assets`, which maps to `sensetwin.assets.cli`.

## Sensor flags are declared once

`--renderer`, `--width`, `--height`, `--no-wrist`, `--no-second-scene`, `--tactile-width`, `--tactile-height`, `--depth-profile` and the `--no-tactile` / `--no-audio` toggles are registered by `sensetwin.sensors.presets.cli`, which both collection and local evaluation call. The flags cannot drift between the two scripts, and a run's sensor block is the same statement whether it was collected or evaluated.

`--depth-profile` is where stereo realism enters: `clean` is exact metric ground truth, `d435` / `d455` / `d405` apply that sensor's baseline, axial noise, quantization and dropout, and a `*_completed` profile adds hole completion on top of the raw holes. The default is `clean`, because a study that wants noise should be able to say so.

## Audio renderer selection

General collection and Sim-26 forward the [rigid work diagnostic level](../sensors/audio/README.md#rigid-work-diagnostics) independently of archive selection. Runtime only passes configuration. A04 replay verification is a separate [Bench option](../envs/sim2real_bench/README.md#a04-replay).

Online rigid audio requires one Newton world. Automatic selection uses declared microphones and measured contacts for compatible scenes and omits audio when declarations are missing. Bench uses its [own capture entry point](../envs/sim2real_bench/README.md#contact-materials). Requesting PBR explicitly requires a supported scene.

| Selection | Behavior |
|---|---|
| `--audio-renderer pbr` | Generate causal microphone features and finalize the physical WAV after close. |
| `--dub-audio` | Use episode zero's PBR WAV as WorldSonus input and save separate model products. |
| `--no-audio` | Omit microphones and audio products. |
| `--substep-forces` | Explicitly request PBR. All PBR runs already save measured pair and point evidence for every solver step. |

Explicit PBR checks [rigid scene evidence](../envs/README.md#rigid-contact-audio) before collection. Sonic Collide supplies the matching diagnostic block assets. Procedural cuboids require explicit acoustic material bindings and compatible simulated densities. Tap lacks observed microphones and a fixture acoustic model. Wipe requires deformation and local traction evidence. Combining `--no-audio` with `--audio-renderer pbr` is also invalid. These checks apply before collection starts. PBR collection uses a fixed horizon. Success is recorded while reset is deferred and the episode timeout is extended beyond `--max-steps`, so the final acoustic state is saved before any automatic reset and the episode is recorded as a max-steps truncation with its original success label.

```mermaid
sequenceDiagram
    participant CLI as collect CLI
    participant ENV as Eligible environment
    participant CAP as same-run audio capture
    participant PBR as PBR finalization
    CLI->>ENV: preserve task audio entries + enable automatic contacts
    ENV->>ENV: render the current PBR interval for training
    ENV->>CAP: episode 0 control-step observation and resolved poses
    CAP->>CAP: save observation, point archive and pair sidecar before reset
    ENV->>ENV: close
    CAP->>PBR: apply saved automatic contacts to the observation
    PBR-->>CLI: audio/rendered.wav and video_pbr.mp4
```

For example:

```bash
python scripts/collect.py \
  --task SenseTwin-Sonic-Collide-v0 --audio-renderer pbr \
  --episodes 1 --out outputs/sonic_collide_pbr
```

The run directory contains `audio/audio_observation.npz`, `audio/automatic_contacts.npz` with measured points, `audio/contact_substeps.npz` with pair evidence, `audio/rendered.wav` and `video_pbr.mp4`. Dataset and HDF5 features are causal Log-Mel patches from the live PBR stream. Collection finalizes the WAV directly from sidecars after environment close. Optional dubbing preserves that WAV.

`summary.json` carries the additive PBR report under `audio.render`, including encoded-WAV peak/RMS/gated-RMS metrics, event timing and modal-energy allowance diagnostics. Silence is legal during ordinary collection. The explicit `python scripts/benchmark_sonic_collide.py --render` acceptance path instead emits report schema `sensetwin.sonic_collide_benchmark.v6` and applies physical acceptance gates; loudness, full RMS, gated RMS and active-friction levels are informational, while active-friction continuity/silence and the physical evidence checks remain hard gates. It is not part of the collect CLI. The formal duration-bounded entry is `python scripts/benchmark_sonic_collide.py --render --bounded-render-seconds N`, which repeats the fixed artifacts through both apply and render; `--bounded-render-seconds` requires `--render`. `--bounded-apply-seconds N` remains apply-only and cannot be combined with `--render`; the two bounded modes are mutually exclusive. A successful diagnostic render whose formal acceptance fails does not publish `--wav-out`.

## Flag groups that carry a design decision

The table below states `scripts/collect.py`'s defaults; `scripts/run_task.py` and `scripts/eval.py` have their own task, controller and episode defaults.

| Flag | Default | Why it is not just a default |
|---|---|---|
| `--task` | `SenseTwin-PegInsert-v0` | The task is a registered identifier, so `--list-tasks` enumerates what exists rather than what a path points at. |
| `--robot` | `franka_robotiq_gelsight` | The robot profile decides the pad type, the fingers and the action channels together. |
| `--controller` | `auto` | `auto` selects the task's dedicated scripted expert and its horizon; a named controller overrides the expert, while the horizon stays the task default unless `--max-steps` is given. |
| `--renderer` | `ovrtx` | The collection default is the path-traced backend for showcase quality; `newton_warp` is the fast batched tracer and the backend the repository's numbers were measured with. |
| `--num-envs` / `--episodes` | `1` / `1` | A wave is a batch of environments; single-instance deformable and fluid scenes must stay at one. |
| `--only-success` | off | Keeps only successful trajectories, and exits non-zero when the requested count cannot be met — a silent shortfall is not a dataset. |
| `--fps-points` | `1024` | Fixed point budget per frame in an exported `(T, N, 6)` cloud; the budget is what makes clouds stackable. |
| `--no-pointcloud` | off | Skips online point-cloud/FPS/voxel capture and geometry exports for faster collection; RGB, depth, force, audio and automatic-contact capture remain enabled. |
| `--voxel-size-mm` / `--voxel-fine-mm` | `10` / `8` | The coarse and fine grid edges of the exported voxel representation, in millimetres. |
| `--export-dense-voxel-h5` | off | Embeds dense occupancy + colour grids in the HDF5; off keeps the archive small. |
| `--hdf5-compression` / `--no-zarr` | `lzf` / off | Storage choices for the archive, not for the observation contract. |
| `--save-3d-video` | off | Render a 3D point-cloud/voxel MP4. |
| `--audio-renderer` | task default | Request PBR explicitly. |
| `--dub-audio` | off | Postprocess PBR pressure with WorldSonus. |

## Precedence: a recorded block beats a flag

Collection writes the sensor block it resolved into `source.sensor_config`. Local checkpoint evaluation restores that block before building the environment, and the policy loader then refuses a checkpoint whose recorded `spec_hash` differs from the rebuilt environment's, so `--width`, modality toggles, tactile settings and audio settings are all *collection* defaults an evaluation inherits rather than re-decides. Explicit flags remain available and their defaults now match collection, but recorded provenance wins.

```mermaid
flowchart LR
  FLAGS["collect flags + task defaults"] --> CFG["resolved sensor block"]
  CFG --> SRC["dataset `source.sensor_config`"]
  SRC --> CKPT["checkpoint provenance"]
  CKPT --> EVAL["eval environment"]
  EVAL --> HASH{"spec_hash matches task?"}
  HASH -->|yes| ROLL["closed-loop rollout"]
  HASH -->|no| REFUSE["refuse the mismatched task"]
```

A checkpoint collected before the block existed falls back to the flags, and the right answer is still to reuse the values the collection run recorded. Remote Pi0.5 evaluation is the exception: an external server carries no collection provenance, so its scene is stated explicitly by evaluation flags.

## Recording and export

`--export` turns a recording into a dataset, and `--export-space` / `--export-representation` choose the space and the action representation written. On the `run_task` path, tool poses are recorded whenever forward kinematics is available, whatever the export space says, because a conversion may later be asked for the end-effector space and a recording that could not answer would have to be collected again; `collect.py` passes `record_ee=False`, so its episodes do not carry them. The cost of recording them was measured at `4` environments × `45` steps: `0.9 %` of the loop.

## Environment variables

| Variable | Effect |
|---|---|
| `PXR_WORK_THREAD_LIMIT=1` | Keeps the USD runtime from oversubscribing host threads in a scripted run. |
| `WORLDSONUS_ROOT` | Enables the optional external neural Foley dubbing. |
| `SENSETWIN_PBR_ASSETS_ROOT` | Overrides the acoustic engine's asset root. |
| The variable named by a Pi0.5 policy file | Supplies the OpenPI API key; the value is never written to a summary. |

## Documents

- [Recording schema](../learning/recording/schema.md) — what a run writes and how it is read back.
- [Policy presets](../learning/policies/configs.md) — the shipped configurations and the chunk-execution knob.
- [Runner](runner.md) — the execution-engine split behind these scripts.
- [Audio tier](../sensors/audio/README.md) — entry renderer strategies, same-run capture and offline listener pressure.
