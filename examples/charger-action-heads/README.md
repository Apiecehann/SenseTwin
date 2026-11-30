# ChargerSocket action heads

Academic reference commit `992bf3be9af744eaa36c5c2bac6cba4450d1586a` of
[NTUMARS/ODE-POLICY](https://github.com/NTUMARS/ODE-POLICY). Each run snapshots the
configuration, adapter, trainer and the pinned upstream working tree. The latter's
two loss functions have an optional return value for reporting existing loss terms.
The frozen visual encoder fingerprint and the hash and seed of each independently initialized
head are recorded in `initialization.json`.

- ODE follows the upstream ODE-MLP configuration with a 512-wide field, Euler with
  one substep, joint-space perturbation of 0.01 rad, and a 12-component diversity
  head. The integrator starts from absolute measured joints at reset and carries
  the previous command between blocks. Upstream arm and gripper labels use
  different storage offsets. The adapter puts the command applied at pre-step
  observation t into the first target for each. The recorded continuous gripper
  command trains the integrated gripper state and is sent continuously during
  rollout with limits [-1, 1]. No synthetic gripper ramp is added.
- FM follows the upstream FM-DiT configuration with unit Gaussian base noise,
  linear interpolation and velocity MSE, and ten midpoint steps when sampling.
  Its two historical action slots follow the reference window convention. Both
  heads train and execute eight new control steps per chunk and use a three-frame
  history, with first-frame padding at episode start.
- Inputs are per-camera 4×4 SigLIP 2 spatial features and the 16 policy state
  channels. The frozen encoder runs in evaluation mode for cache generation and
  rollout. The optimizer trains the fresh projection and action-head parameters.
  All 60 audited expert episodes contribute to training and normalization.
  Live images use the same JPEG quality 90 and subsampling 0 as the recordings.
  The DINOv3 configurations instead retain the native 16×16 patch grid and use
  a trainable convolution/GroupNorm/SpatialSoftmax neck for each camera.
- `loss.csv` holds raw totals and components for every optimizer update. For ODE
  the total is scaled integrated arm MSE + 0.1 × gripper term + diversity term.
  FM reports velocity MSE for arm and gripper, with the mean over all eight action
  channels as its total. The training objectives have different scales and meanings.
- Runs use 2,000 warmup updates, cosine decay to 1% of the peak learning rate,
  and EMA inference weights. Both loss components and learning rate are recorded
  in CSV and TensorBoard. The examples retain the 200-epoch minimum and plateau
  stopping budget; their cosine horizon is that minimum epoch budget. A configured
  `total_updates` instead sets an exact optimizer-step budget. Continuation uses
  exactly `--additional-updates`, with its own warmup and cosine schedule.
- For configurations without a fixed budget, plateau detection uses disjoint
  means over 500 updates of ODE joints plus the configured gripper weight,
  excluding the separately fitted diversity likelihood. FM uses velocity MSE.
  A new mean
  must beat the last significant best by at least 1% of its absolute value, with
  a 1e-8 denominator floor. A significant improvement resets the counter.
  A final checkpoint is published at an epoch boundary only after 200 full epochs
  and at least 10,000 updates since the last significant improvement.
- Every checkpoint stores raw/EMA weights, optimizer, schedule, RNG and stopping
  state. Use `--resume checkpoint.pt` with the original config to finish an
  interrupted phase in a fresh output directory. Use `--continue-from` with
  `--additional-updates` for a new scheduled phase. Legacy checkpoints with
  missing optimizer/EMA state produce a warning and are recorded as warm starts.
- `--image-transport raw` on the evaluator reproduces the previous live image
  path for an A/B test. Use a separate `--test-output`: old completed results
  without matching model, adapter and input identity are refused.
- Five fresh seeds generate independent plug XY and yaw. Both policies use the same
  five layouts and each produces a separate success rate. Expert rollouts reuse the
  exact test task sheet for overlays. The wrist camera projects world paths through
  each recorded frame's camera pose. Recorded videos and trajectory comparisons are
  listed under each head's test directory.

## ODE stability retry

The original ODE run stopped at update 24,081 with a non-finite gradient norm
after a sharp spike in the integrated joint loss. The retry starts with the same
fresh seed and reduces the AdamW learning rate from 3e-4 to 1e-4. It also limits
the joint component of the post-diversity vector field to +/-0.75 normalized
action units per control step, in both training and inference. The largest
measured expert joint step was 0.5324 normalized units across all seven joints,
including the transition from the measured reset positions. The gripper state,
observation conditioning, loss and platform rule use the original configuration.
The new run is stored separately under ode-stable.

## DINOv3 spatial features

`dinov3-ode.yml` and `dinov3-fm.yml` use frozen DINOv3 base features, 64 spatial
keypoints per camera, AdamW betas (0.95, 0.999), and weight decay 1e-6.
Both select `task-seating.yml` and an exact 188,400-update budget (200 epochs
for the audited dataset and batch size). The ODE learning rate is 1e-4;
the FM learning rate is 3e-4. The encoder and optimizer changes form one
experimental comparison; it does not isolate the encoder's causal effect.

Run `examples/cache_charger_features/run.sh` from the repository root first.
This downloads weights through the configured mirror, reads the already-decoded
HDF5 images and builds a separate signed FP16 cache. Historical pooled caches
are preserved. Training maps the FP16 files read-only and prefetches one batch
into pinned host memory; only sampled batches become FP32 on the GPU.
The cache requires about 44.5 GiB for 60,698 dual-camera frames, calculated as
frames × 2 cameras × 768 channels × 16 × 16 positions × 2 bytes.

Pass `dinov3-ode.yml` to `tools/train_charger_action_head.py --head ode`, first
with `--smoke` in a fresh output directory, then without it for full training.
The corresponding FM configuration uses `--head fm`. Set `HF_HUB_OFFLINE=1`
after downloading and retain the same `HF_HOME` for training and evaluation.
Evaluate the saved EMA policy with `tools/eval_charger_action_head.py` and a
fresh `--tests` directory for the seating task sheets. Existing expert recordings
can be supplied through `--expert-reference` for the same five layouts.
`tools/score_charger_action_heads.py` reports both success definitions and
minimum/final object-position errors from each recording, in millimetres.

The recovery retraining example is `run-dinov3-ode-v4.sh`. It reuses the existing
audited recovery dataset and DINOv3 cache, trains an EMA head, and evaluates both
four- and eight-action replans on the historical layouts. The setting with more
seating successes is evaluated on the randomized layouts, using eight on a tie.
