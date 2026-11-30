# 09 Policy — the cube-in-plate loops

The second task's staged loops, measured the way §10's are: the commands, the numbers they produced, and what
those numbers do and do not say. §10's closing caveat applies to these tables too — they ran before a trial was a
seed, and before a collection ran the evaluation's plant.

### 10e. The cube-in-plate loop: fifty demonstrations, a 20,000-step budget, a hundred evaluations

The three stages on the second task, both cameras observed throughout, and the budget stated the way the reference
framework states it — **20,000 optimiser steps** rather than a number of epochs (`--steps`, §8):

| Stage | Command | Result |
|---|---|---|
| collect | `--task OSL-CubePlate-Franka-Warp-v0 --mode collect --controller scripted --num-envs 64 --episodes 64 --seed 3 --camera-observe wrist --camera-observe scene --video-env all --export hdf5 --export lerobot --export-space joint --export-representation absolute --export-successful-only --export-limit 50` | **61 of 64** succeeded (95.3 %); the dataset is the first **50** of them — **18,752 frames** — in **197.0 s** of stepping, over a recording of 84,480 frames in **870 MB** |
| train | `--camera wrist --camera scene --chunk 32 --steps 20000 --batch-size 64 --hidden-dim 256 --dim-feedforward 1024 --enc-layers 4 --dec-layers 7 --nheads 8 --latent-dim 32 --pretrained --device cuda:0 --seed 1` | **33.20 M** parameters, **86 epochs = 20,210 steps** in **7,550.7 s** (**0.374 s/step**), best validation loss **0.11621** at epoch **80**, offline error **0.02014** over 3,750 held-out frames (worst channel `arm.gripper` **0.04951**) |
| evaluate | `--checkpoint <train>/policy.pt --num-envs 20 --episodes 20 --seed {21..25} --camera-observe wrist --camera-observe scene --no-video` | **0 of 100** episodes succeeded, every one of them ran the **660**-step horizon |
| evaluate | the same five waves with `<train>/policy_last.pt` | **0 of 100** again |
| the teacher | the same five waves with `--controller scripted --diagnostics force` | **70 of the same 100** layouts: **19, 16, 17, 18 and 0** of 20 |

- **The model reads its pictures.** Its decoder's attention over memory, read from the evaluations' own recordings:
  **camera:wrist 46.31 % / camera:scene 52.43 % / observation 0.92 % / latent 0.34 %** — **98.74 %** on the two cameras
  against §10d's 98.64 %. What the attention could not show is *what the run did with the answer*, which is below.
- **The closed loop was served in the wrong action space, and that is what the hundred zeros are.** A recording stores
  the **resolved** target (`docs/10-export` §2): `robot/action/joint_targets` is `0.5 * a + default`, an affine coding
  whose scale the spec declares (`ActionSpec.scale`, `0.5` on the arm) and whose offset is the asset's default pose. The
  scripted expert undoes that before it emits a channel (`control/scripted.py`); the gripper needs nothing undone,
  because its recorded channel *is* its channel — which is why the gripper command the run applied equalled the model's
  own output to every digit. `policy.adapter.ModelController` did neither, and wrote the model's chunk — a target in
  radians, which is exactly what it was trained on — straight into the channel, so the run commanded
  `0.5 * target + default`.
- **What that looks like, measured on the recorded twenty-layout wave of seed 21.** Served as the pipeline served it,
  the arm's target is **0.2819 rad** from where its joints actually are (the expert's is **0.0211**), its furthest
  excursion from its own starting pose is **0.847 rad** while its total path is **25.4 rad** — it vibrates where it
  stands — and the cube is **not moved at all** (0.0000 m). With nothing changed but the inverse applied: the target is
  tracked to **0.0491 rad**, the cube moves **0.598 m** (median), the jaws are commanded over **1.3996** of the
  channel's 2.0000, and fifteen of fifteen episodes end on `cube_dropped` at 114–261 steps.
- **Which corrects the earlier reading of this failure**: "the closest approach is the first step" and "the gripper's
  command spans 0.1240" are what a target a servo can never reach looks like, not a policy declining to grasp.
- **The seam converts now** (`policy.actions`): the same twenty layouts through the real pipeline give twenty episodes of
  **104–353** steps, mean **228.8**, all ending on `cube_dropped`, at an object peak speed of **5.66 m/s** against **0.29**.
- **The teacher's rate is not a per-wave constant**: 19, 16, 17, 18 and 0 of 20 across the five waves — the solver is not
  bit-reproducible and this contact chain amplifies a few float32 ULP into "the grip catches everywhere" or "nowhere".
- **One episode recorded a NaN return** (seed 24, env 14, the expert): that wave's `mean_return` is `NaN` with its success rate unaffected, and a return quoted as a dependent variable should know that.

### 10f. The same three stages after the refactor: the serving is exact, the hand is not at the cube

The §10e loop re-run on the surface the refactor settled: the model reads **`policy`** (17 channels — the robot's own
state and the side command) while the run records every state group the task declares, `privileged` beside it, so one
collection serves either arm. The collection states no group of its own: the task config declares the surface and the
recording carries it (`docs/10-export` §6b).

| Stage | Command | Result |
|---|---|---|
| collect | `--controller scripted --num-envs 64 --episodes 64 --seed 3 --export-successful-only --export-limit 50` | **62 of 64** on the fourth attempt (**0, 0, 0, 62** — §10e's regime); the first **50** kept, **23,257 frames** |
| train | §10e's flags with `--steps 20000` | **33.20 M** parameters, **69 epochs = 20,079 steps** in **7,542.3 s**, best validation **0.12329** at epoch **63**, offline error **0.01997** over 4,648 held-out frames (worst `arm.gripper` **0.04734**) |
| evaluate | `--num-envs 20 --episodes 20 --seed {21..25} --no-video`, the best **and** the last checkpoint | **0 of 100** and **0 of 100**; every episode short of the horizon, at a mean of **229–285** of 660 steps |
| the teacher | the same five waves, `--controller scripted` | **70 of the same 100** (19, 16, 17, 18, 0) |

- **The serving is exact, row by row**: the recording's own `robot/action/joint_targets` beside the plan diagnostic's
  answer at all **436** rows of a wave differs by **0.00000 rad** on joint 2 and
  **0.00000** on the jaw — what the model answers is what the articulation is commanded, in the space the demonstrations
  are written in.
- **It begins as a demonstration, and it is not generalization either.** On the collection's own seed and width the
  model's first plan is the demonstrations' first action (joint 2 **−0.60** against **−0.58**, jaw **+0.92** against
  **+1.00**), and it still takes **0 of 64** on those layouts — with **97.5 %** of attention on the two cameras.
- **In the loop the jaws never close.** **0 of 64** episodes ever command the jaw firmly closed and only **20 %** ever
  past half-closed, against **50 of 50** demonstrations closing at a median step of **147** and holding closed. The open
  hand is driven into the cube — peak speed **4.52 m/s** median (**13.97** worst) against their **0.294**, thrown to
  **0.874 m** against their **0.186** and out of the workspace, which ends the episode at a mean **226** steps of 660.
- **Which is downstream of the arm, not the cause of it.** Replaying the *teacher's own* jaw on the same seed, width and
  layouts closes the fingers at the same median step the demonstrations close (**102** against
  **103**), with the cube still — and closes them on each other: opening ratio **0.000** against their **0.167**, which
  is the cube's own width stopping them. The hand is not at the cube when the grip is due, and the open hand then throws
  it out of the workspace at **4.20 m/s** against their **0.294**.
- **What is left is a policy, not a seam.** Offline it reproduces the demonstrations (**0.01997 rad** over 4,648 held-out
  frames, flat across the chunk; jaw mean **−0.395** against **−0.400**), and in the loop its cube still lands on the
  commanded side on only **45–57 %** of episodes where they do it on **100 %** — fifty demonstrations, one layout each.
