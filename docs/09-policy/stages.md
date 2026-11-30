# 09 Policy — the three stages and the four measured loops

## 10. The three stages

- **Collect** writes a dataset: `tools/run_task.py --export hdf5 --export-space joint --export-representation absolute`.
  What the rows hold, and how the observation gets in, is `docs/10-export` §6b.
- **Train** reads one back: `tools/train_task.py --dataset <path> --epochs N` — or `--steps N` for a budget stated in
  the unit two datasets are comparable at (§8).
- **Evaluate** runs the checkpoint: `tools/run_task.py --checkpoint <path> --num-envs 16 --episodes 64`.
- Each stage's record names the one before it: the run's `datasets.json` and the dataset's `source` name the collecting
  run, the checkpoint's `identity` and `dataset` the dataset, the evaluation's `policy.json` the checkpoint — nothing has
  to be remembered between the three.
- `tools/diag_policy_run.py` reads a recorded run back and reports the object's distance to its goal, the closest it
  came and the step it happened on, its highest point and the arm's travel - from the observation columns the run
  already wrote. A closed-loop `success=False` says a run missed the predicate and nothing about how.

### 10a. The first ACT, and what the loop measured

One collection, one training run, one evaluation, reproducible from the three commands above:

| Stage | Command | Result |
|---|---|---|
| collect | `--controller scripted --num-envs 64 --episodes 64 --seed 3` | **63 of 64** episodes succeeded, 25,760 frames, **62.4 s** |
| train | `--epochs 80 --batch-size 64 --chunk 32 --hidden-dim 256 --dim-feedforward 1024 --enc-layers 4 --dec-layers 7 --nheads 8 --latent-dim 32 --device cuda:0 --seed 1` | 10.59 M parameters, **1173 s**, best validation loss **0.0939** at epoch 79 |
| evaluate | `--checkpoint <train>/policy.pt --num-envs 64 --episodes 64 --seed 21` | **0 of 64** succeeded, every episode ran the horizon |

- Offline action error on the held-out 13 episodes (5,240 of the 51/20,520 frames): **0.0187** in the actions' own units
  (mean absolute, per channel) — **0.0120 rad** averaged over the seven arm joints, worst **0.0302** on `panda_joint6`,
  and **0.0656** on the gripper's `[-1, 1]` width command, the worst channel in the vector and the one that decides the
  grasp. That channel spans **12 mm per jaw** - 40 mm at the open endpoint, 28 mm at the closed one - so 0.0656 is
  **0.39 mm per jaw**, about a third of the **1.3 mm** of interference that produces the 15 N grip the task is tuned
  for. The chunk replays open loop for 32 steps, the arm realises about a sixth of each commanded step, and nothing
  corrects the error until the chunk runs out.
- The KL term collapses: 1.23 at epoch 1, 0.006 at epoch 44, 0.0007 at epoch 80 — a fixed KL weight this large makes
  the CVAE deterministic.
- **Closed loop, on 64 unseen layouts: 0 successes.** `tools/diag_policy_run.py` on a recorded 16-layout run: the
  object's distance to the goal is **smallest at step 0** in all 16 episodes, its highest centre **0.0300 m** - its
  resting height, so it never leaves the table - the arm travels **0.83 rad**, the gripper command sweeps **0.52** of
  its range.
- **The return is not a progress signal on this task.** On the *same* 16 layouts the trained policy collects **28.161**
  and the **zero controller** (default pose, touching nothing) **28.169** — 0.03 % apart; the scripted expert, on its
  own 64 layouts, collects **28.004** while succeeding 63 times out of 64. Every reward term is a small per-step density
  over a 22 s episode, so the return mostly measures the floor of an untouched scene; `docs/05-logger.md`'s aggregate
  records a run, it is not the study's dependent variable.
- The pipeline is verified — the three stages carry a dataset, a checkpoint and an identity between them — and the policy
  it trained **does not do the task**. Two candidate causes, neither measured: the **plant mismatch** of §4 and the
  per-chunk error above.

### 10b. The same loop with a pretrained encoder on one camera

One collection, one training run and one evaluation with **two** encoders — the wrist through timm's pretrained
`vit_tiny_patch16_224`, the scene through the default torchvision ResNet:

| Stage | Command | Result |
|---|---|---|
| collect | `--controller scripted --num-envs 2 --episodes 2 --camera-observe wrist --camera-observe scene --video-env all --export lerobot` | **2 of 2** episodes succeeded, 279 steps, **30.6 s**, camera group `(777600,)` = 2x270x480x3, 558 frames exported over both views |
| train | `--camera wrist --camera scene --encoder wrist=timm --encoder-model wrist=vit_tiny_patch16_224 --encoder-weights wrist=pretrained --chunk 16 --epochs 3 --hidden-dim 128 --dim-feedforward 512 --enc-layers 2 --dec-layers 4 --nheads 4 --latent-dim 16` | **18.26 M** parameters, **5.2 s** for 3 epochs over 279 frames, offline error **0.209** on the held-out episode, 73.28 MB checkpoint |
| evaluate | `--checkpoint <train>/policy.pt --camera-observe wrist --camera-observe scene --num-envs 2 --episodes 2 --max-steps 150` | 150 steps in **15.4 s**, **0 of 2** episodes finished; the `attention` diagnostic split **72.17 % wrist / 27.24 % scene** |

- **Every train row below states its sensor side in a model file.** `tools/train_task.py` has no camera flag and no
  encoder flag: which views a model reads, and what reads each one, is one `sensors:` block in the sheet
  `--model-config` names, and the shape a row states (`--chunk`, `--hidden-dim`, ...) is that same sheet's keys (§13). A
  row's `--encoder wrist=timm --encoder-model wrist=vit_tiny_patch16_224 --encoder-weights wrist=pretrained` is
  `{source: wrist, name: timm, model: vit_tiny_patch16_224, pretrained: true}` under `encoders:` — the same
  configuration, which `tests/tools/test_train_task_sensors.py::test_it_reads_a_camera_through_the_encoder_the_file_names` pins
  to the `wrist=timm:vit_tiny_patch16_224` summary these rows record.
- **What it is.** The pipeline with the encoder tier in it: two cameras read by two blocks, one a pretrained model
  fetched from the hub, the choice in the checkpoint's configuration, loaded with the hub switched off — **2.54 s** with
  `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1` set, a fetch that would fail rather than be slow. Both runs' own
  recordings are turned into mp4s by `tools/video_from_recording.py`.
- **Scope of this number.** A result about pretrained encoders: the split is **one training episode** and **three epochs**,
  so 0 of 2 says only that a model trained for 5.2 s does not solve the task. The experiment it makes possible is the
  same episodes, epochs and architecture with a random body — one entry's `pretrained: false`, not run yet.

### 10c. One camera read out of a two-camera collection

The same collection as §10b — not a second export, not a second collection — read by a model that names **one** camera:

| Stage | Command | Result |
|---|---|---|
| train | `--camera wrist --encoder wrist=timm --encoder-model wrist=vit_tiny_patch16_224 --encoder-weights wrist=pretrained --chunk 16 --epochs 3 --batch-size 32 --hidden-dim 128 --dim-feedforward 512 --enc-layers 2 --dec-layers 4 --nheads 4 --latent-dim 16` | **7.02 M** parameters (against §10b's 18.26 M), **2.3 s** for 3 epochs, offline error **0.199**, 28.19 MB checkpoint; the log line is `cameras ['wrist'] at 480x270 of ['scene', 'wrist'] held (not read: ['scene'])` |
| evaluate | `--checkpoint <train>/policy.pt --camera-observe wrist --camera-observe scene --num-envs 2 --episodes 2 --max-steps 150 --video --video-env all` | 150 steps in **15.0 s**, **0 of 2** episodes finished; the `attention` diagnostic names **three** memory groups — **98.91 % camera:wrist / 0.64 % observation / 0.45 % latent** |

- **What it is.** A one-camera model trained from a two-camera dataset, run in the run that dataset was recorded from:
  `identity.cameras` is `['wrist']` while `cameras_held` is `['scene', 'wrist']`, the evaluation declares the
  *collection's* surface (`0f7c2f698933219f`), and `ModelController` hands the model the wrist's slice of a two-view
  camera group. The `attention` split and the panel video derived from the evaluation's own recording are the evidence:
  the scene's frames were rendered and never read.
- **Scope of this number.** A way to run a two-camera-trained model in a **one**-camera run: the spec hash pins the
  surface the demonstrations *were collected from*, and a wrist-only run is a different surface (`75e4b171e8f1a55f`, §7a).
  It removes the *other* requirement: a model reading fewer cameras needs no dataset or run carrying fewer.

### 10d. The same loop with two cameras, at §10a's budget, evaluated as one wave

The three stages at the width the earlier loops used — 64 scripted episodes, 80 epochs, 64 evaluations — with two
cameras observed in every one. Each stage is **one process**: one wave of 64 environments to collect, one GPU process to
train, one wave of 64 environments stepped by the policy to evaluate.

| Stage | Command | Result |
|---|---|---|
| collect | `--controller scripted --num-envs 64 --episodes 64 --seed 3 --camera-observe wrist --camera-observe scene --video --video-env all --export lerobot --export-space joint --export-representation absolute` | **64 of 64** episodes succeeded, 25,401 frames exported, **125.6 s**; the recording holds **51,072** frames (399 steps x 2 views x 64 worlds) in **524.78 MB**, camera group `(777600,)` = 2x270x480x3 |
| train | `--camera wrist --camera scene --chunk 32 --epochs 80 --batch-size 64 --hidden-dim 256 --dim-feedforward 1024 --enc-layers 4 --dec-layers 7 --nheads 8 --latent-dim 32 --pretrained --device cuda:0 --seed 1` | **33.20 M** parameters (a pretrained torchvision `resnet18` behind each camera), **9516.3 s**, best validation loss **0.15644** at epoch 80, offline error **0.03064** on 5,161 held-out frames (worst channel `arm.gripper` **0.06580**), 133.17 MB checkpoint |
| evaluate | `--checkpoint <train>/policy.pt --num-envs 64 --episodes 64 --seed 21 --camera-observe wrist --camera-observe scene --diagnostics force,plan,attention --export hdf5` | **0 of 64** succeeded, every episode ran the **660**-step horizon, **137.5 s** with its frames; attention **camera:wrist 45.94 % / camera:scene 52.70 % / observation 1.05 % / latent 0.30 %** |

- **What it is.** The experiment §10b said it was not: a camera-conditioned ACT at §10a's budget — 51 training episodes
  (20,240 frames) and 13 held out (5,161), by episode, the same 80 passes at batch 64. **The model reads the pictures**:
  98.64 % of the decoder's attention over its memory goes to the two camera groups against 1.05 % to the 27
  proprioceptive channels and 0.30 % to the latent, the split read against the token counts the encoders emitted (§7a).
  The resident frame store is **18.4 GiB** of `uint8` — §7a's docstring's number for two views of this collection, on a
  box with 31.3 GB — so the per-batch gather is what makes it trainable at all.
- **Scope of this number.** A policy that does the task: 0 of 64, and §10a's own diagnostic. `tools/diag_policy_run.py`
  on the evaluation's own export: distance to the goal **smallest at step 0 in all 64 episodes** (median final 0.171 m,
  best 0.111, worst 0.298), highest centre **0.0300 m**, arm travel **0.845 rad** against §10a's 0.83, gripper command
  spanning **0.148** of its range against §10a's **0.52**, offline error *worse* (0.03064 against 0.0187;
  grasp-deciding channel 0.06580 against 0.0656).
- **An evaluation is a wave, and width is the same knob as for a collection.** The policy is asked for the whole batch
  every control step, so N environments are N closed-loop episodes in one process — `docs/08-runtime.md` §4's shape with
  a model in the loop:

  | width | episodes | stepping [s] | env-steps/s | s/episode | total [s] |
  |---|---|---|---|---|---|
  | 16 | 16 | 73.9 | 142.9 | 4.62 | 100.1 |
  | 64 | 64 | 115.4 | 366.0 | 1.80 | 149.6 |
  | 256 | 256 | 270.4 | 624.9 | 1.06 | 378.3 |

  **Sixteen times the episodes cost 3.66x the stepping time** (73.9 s to 270.4 s), so throughput rises 4.4x: one process
  evaluates **256 closed-loop episodes in 4.5 minutes** of stepping, where the same episodes one environment at a time
  are at least **4.0 h** — `docs/08-runtime.md` §4's 85.6 ms per control step at one environment is that floor,
  measured with a controller that asks a policy nothing. Keeping the frames at 64 environments costs **22 s** (137.5 s
  against 115.4 s).
- The evaluation is **reproducible at a fixed width**: 64 environments at seed 21 report the same mean return
  (**28.839**) with the run's frames kept and with `--no-video`, and the same 660 steps.

The tables above ran before **a trial was a seed** and before **a collection ran the evaluation's plant**: `--seed 3
--num-envs 64 --episodes 64` now seeds trials 0..63 individually (`docs/08-runtime` §6) and the expert now demonstrates
on the arm a policy is evaluated on (`docs/09-policy` §4). Their counts stand; their layouts and plant do not.
