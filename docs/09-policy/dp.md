# 09 Policy — Diffusion Policy, its denoiser, its sampler and its schedule

## 11. Diffusion Policy

- `policy/diffusion.py` is the architecture (Chi et al., 2023): a **denoiser over the action horizon** that predicts the
  noise a demonstrated chunk was corrupted with, and an inference loop that starts from noise and removes it again over a
  fixed ladder of steps. Which network does the denoising is a configuration entry and a flag — the published one-
  dimensional convolutional U-Net, or a transformer over the horizon (§11c) — while the schedule, the ladder, the seed,
  the observation's embedding and the encoder each sensed input is read through belong to the model and are the same
  whichever is named. It is a different *kind* of model from ACT and not a variation of it: ACT's loss is the distance
  between two chunks and one answered chunk costs one forward pass; this one's loss is on the noise and one answered chunk
  costs `inference_steps` passes of a smaller network, and the chunk is a **sample** from a distribution of chunks rather
  than a single answer.
- **The published configuration is the defaults**: the U-Net's `down_dims` (256, 512, 1024) is a width of 256 at three
  levels, `kernel_size` 5, `n_groups` 8, a 128-wide step embedding, 100 training timesteps on the cosine schedule
  (`squaredcos_cap_v2`), and `prediction_type` epsilon. The two this study changes are the task's — the observation and
  action widths — and the chunk length (the published configuration predicts 16 steps and replays 8 of them). Measured by
  `tests/policy/test_diffusion.py`, at this task's widths (27 observation channels, 8 action channels, a 16-step chunk):
  the U-Net at the published 256 is **36,150,152** parameters, **3,056,264** at 64 and **1,052,936** at 32; the
  transformer denoiser at the same widths and depths is **2,826,120**, **304,008** and **141,704**.
- **The condition is FiLM, not attention.** Each block of the denoiser predicts a per-channel scale and shift from
  `[step embedding, observation embedding, one vector per sensed input]`, which is what lets one denoiser answer a
  different chunk for every observation in a batch. The step is a sine ladder through a two-layer MLP; the observation is
  one small MLP; an input is read by the encoder that reads it everywhere else in this repository (§7b, §12 — one block
  per input, named in the configuration and carried by the checkpoint) and its cells are **averaged** into one vector —
  the published hybrid encoder's spatial-softmax keypoints are not copied, because the encoder tier is the seam a run
  states an input through and a second pooling would be a second answer to what its array becomes. Every run of this
  model so far reads cameras, so the vector is one per camera.
- **There is no attention to explain, so the diagnostic refuses by name.** `DiffusionPolicy` exposes no
  `attention_groups` and declares no diagnostic (`ModelPolicyBase.DIAGNOSTICS` is empty where ACT's is `attention`), so
  an evaluation's default set does not include `attention` for one — the model the run is about to load is read off the
  checkpoint before the scene is built (`docs/11-recording` §8) — while a run that asks for `attention` on it is refused
  with the reason rather than recorded as zeros. The `vit` denoiser holds attention *inside* it, over the action horizon,
  and that changes nothing here: a model's diagnostics are a class-level fact read off the model word before anything is
  built, so they cannot depend on a configuration field, and a channel for a transformer denoiser's own attention would be
  a diagnostic feature and not a denoiser variation. `policy.attribution` needs no cooperation — it differentiates the
  answer with respect to the pixels, through whatever the model does — and works on this one as it stands
  (`docs/07-visualization` §10).
- **The chunk is the horizon and the horizon is the replan.**
  `policy.adapter.ModelController` replays the chunk a model answers, for every model, so the published
  `n_action_steps` (replay fewer actions than were predicted) is not modelled: `chunk_size` is both the length the
  network mixes over and the number of control steps a run replays before asking again.
- Which cameras a model reads is a **selection from** the views a run observes, one encoder each, exactly as it is for
  ACT (§7a): a two-camera collection and a one-camera diffusion policy is the ordinary case, and the frames reach the
  network in the renderer's own layout.
- **`tools/train_task.py --model dp` trains it**, on the same dataset as ACT and through the same loop (§8);
  `examples/train-dp/run.sh` is the invocation, and it states the budget in optimiser steps because that is the unit two
  models are comparable at when one of them answers a chunk with a hundred network passes. A flag of the other model is
  refused rather than ignored: `--dim-feedforward` is a transformer's and `--diffusion-steps` a denoiser's, and `--nheads`
  is attention's — read by ACT's transformer and by a transformer denoiser, refused by the U-Net, which has no heads to
  configure.

## 11a. The sampler: two schedules, a deterministic ladder, and the bound

- **Two published schedules, one default.** `linear` ramps the per-step variance from `beta_start` to `beta_end` over
  the training steps (Ho et al., 2020); `squaredcos` takes `alphabar(t) = cos((t/T + s)/(1 + s) * pi/2)**2` and caps one
  step's beta at 0.999 (Nichol & Dhariwal, 2021). The released Diffusion Policy configurations state the cosine one, and
  `tests/policy/test_diffusion.py` measures why: over the published 100 training steps the **linear** ramp of `1e-4` to
  `2e-2` leaves **0.3636** of the signal at its last step, so the noisiest training sample still shows the model a third
  of its target, while the **cosine** schedule's last step is pure noise (`alphabar` **4e-5**).
- **The ladder is a subset of the training grid.** `inference_steps` rungs are evenly spaced over the schedule and
  deduplicated, so a ladder shorter than the schedule is a coarser walk over the *same* schedule rather than a second
  one; `inference_steps > diffusion_steps` is refused, because a ladder cannot have more rungs than the schedule has
  steps. One answered chunk costs `inference_steps` network passes (`DiffusionPolicy.inference_steps`, counted by a test)
  against ACT's one, which is why a budget that compares two models is stated in optimiser steps
  (§8) and not in chunks.
- **The sampler is DDIM with `eta = 0`, and it is deterministic.** Each rung keeps the estimated chunk and puts back the
  noise the next rung would have added, and the noise the whole call starts from is drawn from a generator the model
  seeds from `DiffusionConfig.sample_seed` — the run's `--seed`, carried in the checkpoint. So an answered chunk is a
  function of its observation and an evaluation of a checkpoint is reproducible to the bit. The price is stated rather
  than hidden: the same observation always yields the same sample, so a many-sample estimate of the model's own variance
  is not available from a `ModelController`. The published inference draws from the ambient generator, which makes a
  recorded number depend on how many calls preceded it.
- **The chunk estimate is bounded, into the range the demonstrations covered.** This is not numerical tidiness. DDIM's
  estimate divides by `sqrt(alphas_cumprod)`, which is `4e-5` at the top of a 100-step schedule, so a noise prediction
  that is wrong by an ordinary amount becomes an estimate **more than a hundred times** the size of any demonstrated
  action and the ladder does not converge — the factor and the divergence are what
  `tests/policy/test_diffusion.py` asserts. The published implementation clips into `[-1, 1]`, which is the range its
  min-max normalisation maps the data onto; here the bound is `Normalizer.action_range` — the per-channel minima and
  maxima of the demonstrated actions, which the statistics carry when they were fitted from a dataset. Measured on the
  same test file's deterministic fixture at a sixty-epoch budget: the model's held-out offline error is **0.51** in the
  actions' own units, against an untrained model's **0.69**.
- **A normaliser that states no range is refused by name.** Statistics assembled from a mean and a deviation describe a
  distribution and not a span, so `DiffusionPolicy.sample` says so instead of guessing a multiple of a standard
  deviation; `policy.normalize` states the field, keeps it optional, and a checkpoint that predates it is still readable
  (§9). A test drives the whole path with a denoiser that inverts the corruption exactly for a chosen chunk and reads
  that chunk back — the one implementation a sampler can be checked against without training.

## 11b. Training it, and what is not modelled

- **The objective is the noise's mean squared error, over the valid rows only.** A training sample is a demonstrated
  chunk, a timestep drawn uniformly over the schedule and standard normal noise: the chunk is corrupted by the
  schedule's own strength and the network is asked for the noise back. The reported terms are `{"mse"}` — the objective
  *is* the term — which is what the loop reads by name (§8). Measured on the test file's deterministic fixture, sixty
  epochs at `hidden_dim` 32: the first epoch's MSE is **0.986** and the last is **0.381**, where a model that answered
  the noise's mean would sit at 1.0. Masking the padded tail is the same choice as ACT's L1 and for the same reason: a
  batch's loss must not depend on how much padding it happened to hold, and the frames nearest an episode's end must not
  be the ones with the weakest gradient. The published loop always has a full horizon, because it samples its start
  index with a margin.
- **The timestep and the noise come from the ambient generators**, which `tools/train_task.py --seed` seeds
  (`tools.train_task.seed_everything`); the split and the shuffling the *loop* makes use their own generator, and the
  sampler uses the model's. A training run is reproducible from its seed, and the measurement of that is the test that
  measures the loss falling.
- **What is not modelled, and why.** `n_obs_steps` > 1: the published configuration conditions on two or three
  observations, and this repository's runtime hands a model **one** observation per step — a group carrying history is
  refused by `ModelController._published`, so a model that read two frames of the same camera would need a task-side
  change first. `n_action_steps` < the horizon, as §11 says: the runtime replays the chunk. `prediction_type` sample or
  velocity: the objective is epsilon-prediction, and a configuration field with one value would be a field that says
  nothing. An **EMA of the weights**, which the published training keeps and samples from: this loop's checkpoint is the
  weights the optimiser left, and the best validation epoch's at that (§8). Receding-horizon temporal ensembling: it
  changes how often a model is asked, which is `policy.adapter`'s business and not this model's, exactly as ACT's
  temporal aggregation is (§7). And the published **transformer variant's own shape**: it conditions by cross-attending to
  the observation encoder's per-cell *tokens* and is deeper than three blocks. Neither is copied, for the reason §11c
  states — the observation has to reach either denoiser the same way for a comparison between them to be about the mixing
  — and the depth is a field (`DenoiserCfg.depth`) rather than a constant.
- **The optimiser settings are the loop's, not the published paper's.** `policy.train.fit` is one loop for both models
  (§8), so the learning rate, the weight decay, the batch size and the budget are its arguments and the tool's defaults
  are ACT's; `examples/train-dp/run.sh` states the published learning rate (1e-4) rather than inheriting 1e-5, which is
  what a run whose numbers are meant to be DP's has to do.
- **The rotation channels of an End-Effector dataset are three independent numbers here too**, so an EE-trained
  diffusion policy is the same proxy an EE-trained ACT is (`policy.act.act_loss` says what is and is not modelled).

## 11c. The denoiser: the convolutional U-Net and the transformer over the horizon

- **The network that answers is a tier of its own** (`policy/denoisers.py`, over `denoisers_contract.py` for the
  interface, `denoisers_blocks.py` for the two networks and the name table, `denoisers_config.py` for the config and
  `denoisers_registry.py` for the resolution), because a diffusion model's network answers
  exactly one question — what noise was mixed into this chunk — and everything else about the call is the model's: the
  schedule, the corruption, the ladder, the seed a sample starts from, the step's and the observation's own embeddings,
  and one pooled vector per sensed input. A denoiser is therefore `forward(sample, condition)`: a
  `(batch, action_dim, chunk_size)` noisy chunk and the `(batch, condition_dim)` vector in, the noise out, in the chunk's
  shape and units. It declares the width it computes in and how deep it is, and nothing else. That contract is what makes
  a second denoiser a *variation* rather than a second model: the two share every part of the call except the mixing.
- **Two ship, `unet` and `vit`, and the default is the published one.** `unet` is the one-dimensional convolutional U-Net
  §11 describes — levels, skips and a FiLM-modulated convolution block — and it is what a configuration that names nothing
  gets. `vit` is a transformer over the horizon: one token per action step, a **learned** position table (the horizon is
  fixed at build time, so a table is exact where a convolution needs a sine ladder), a self-attention over all of the
  tokens per block, and the same FiLM conditioning the U-Net's blocks use. A third is an entry rather than a branch: a
  registered name (`policy.denoisers.register_denoiser`) or `module.path:Attribute`, with the block's own constructor
  arguments on `DenoiserCfg.options` — which neither block that ships takes, and both refuse rather than drop.
- **They are built at the same width and the same depth, and that is the point of the pair.** Width and depth are fields
  of the denoiser's configuration, and a run that swaps `--denoiser unet` for `--denoiser vit` without stating them changes
  one thing: who is allowed to look at whom while the horizon is mixed — a convolution's window against an attention over
  all of it. The parameter counts of the two at the same width and depth are in §11, and they differ because a U-Net
  doubles its width at every level while a transformer's blocks keep theirs; a study that wants equal capacity states a
  depth, which is a field and not a constant.
- **Two axes, both stated by name and both in the checkpoint.** *How the horizon is mixed* is `--denoiser`
  (`DenoiserCfg.name`), and *what reads a camera's frames* is `sensors.encoders` in the model file (§7b, §12 —
  `vit_tiny_patch16_224` is one timm entry away). They are independent: the encoder tier is the model's and is handed
  the denoiser's width, so the same encoder reads the same way whichever denoiser is named, and
  `tests/tools/test_train_task_model.py` trains a run that states both at once. What the file has to carry is which of the
  four it was: the model word stays `dp`, and `denoiser` and `sensors` say which variation of it the weights belong to.
- **The rules that relate two fields belong to the block that reads them.** A window is odd, a horizon has to halve into
  whole steps at the U-Net's depth, and a U-Net's level widths have to divide into its normalisation groups; a
  transformer's width has to divide into its heads, and it reads a horizon of any length — so a chunk of six steps is
  refused by name for `unet` and trains for `vit`. Those checks are made where the block is built
  (`policy.denoisers.build_denoiser`, which also refuses a block that is not a `Denoiser` or whose declared width and
  depth are not the configuration's), the same place an encoder block checks its own shape (§7b). `--nheads` follows the
  same rule: ACT's transformer and a transformer denoiser read it, and the U-Net refuses it by name rather than dropping it.
- **Measured by `tests/policy/test_denoisers.py`**: a block in the test file, named by import path with an option of its
  own, drives a whole model's `act` and training forward; the two that ship are asserted to answer the same shape, to read
  their condition, and not to be one network under two names; and a name nothing builds is refused by name, as is a name
  already taken and a builder that returns something which is not a denoiser.
