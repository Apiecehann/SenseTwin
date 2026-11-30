# 09 Policy — the training loop and the checkpoint

## 8. Training

Vector batches are partitioned by the model's declared groups and channel names.
The fit and held-out evaluation paths use the same partition as runtime; a force
group stays a force group. Multi-group columns must be contiguous in group order.


- `policy/data.py` turns a written `Dataset` into frames and chunks — the only place `export` and `policy` meet. The
  pictures are `data_frames.py` and the tensor set a batch is gathered from is `data_samples.py`; this file is the entry
  point they are read through. It
  selects observation columns **by name** (`"policy"` for a group, `"privileged.cup_pos_in_base"` for one term, the same
  prefix rule) and camera views the same way (`cameras=("wrist",)`, one `Frames` index over the dataset's video arrays),
  then cuts each frame's next `chunk_size` actions, padding a chunk that runs off the episode's end with the last action
  and flagging it in `is_pad`; a chunk never crosses an episode boundary.
- `policy/train.py` is the loop: AdamW, a fixed learning rate, no schedule, the best validation epoch restored at the
  end, no gradient clipping, and the **maximum** gradient norm in the epoch report.
- **One loop, and the model is what says what its loss is.** A batch comes back from the policy as a dictionary whose
  `loss` entry is the objective and whose other entries are the terms it is made of (`TrainablePolicy`), so the loop
  neither supplies a term nor assumes one exists: it averages each term per epoch and reports it by the model's own name
  (`EpochReport.train_terms`, `summary.json`'s `final_train_terms`). ACT answers `l1` and `kl`; Diffusion Policy answers
  the `mse` of the noise it predicted (§11b). What a run is judged by is therefore read by name rather than from a field
  that means one model's idea of it, and a second model needs no branch here.
- **Every draw a run makes is seeded from `--seed`, and they are not one draw.** `tools/train_task.py` seeds `random`,
  `numpy` and `torch` before anything is built (`tools.train_task.seed_everything`): `torch.manual_seed` is the CPU
  generator *and* every device's — `torch.cuda.manual_seed_all` is what it calls — which is what covers the default
  `--device cuda:0`, where the dropout masks are drawn. The split and the shuffling take a `torch.Generator` seeded from
  the same value (`policy/data.py`, `policy/train.py`), so neither depends on the global RNG's history. The loop's own
  tests run on the CPU with `dropout=0.0`, so their bit-reproducibility is a property of that fixture, not of a device.
- **Validation is by episode and the statistics are the training half's**: frames inside one episode are a trajectory, so
  a frame-level split gives a validation loss that is mostly a training loss, and a normaliser fitted over the
  validation episodes puts a little of them into every gradient.
- `policy.train.evaluate` reports the loss **in the environment's own units** — mean absolute error per action channel
  on held-out episodes, no simulator; the check a run should pass before spending roll-outs.
- **The budget is stated in steps or in epochs.** `--epochs` is passes over the training frames, which is what a run
  does; `--steps` is optimiser steps, which is what two runs of *different* datasets are comparable at — the same 20,000
  steps is the same amount of fitting whether the training half holds 12,000 frames or 20,000, and the same number of
  epochs is less of it for the larger one. The two flags are mutually exclusive, a step budget is converted against the
  training half (`ceil(steps / ceil(train_frames / batch_size))`, the last short batch counted), and the run prints and
  records both the epochs and the steps it landed on.
- The loop knows nothing about environments; it takes batches, so it is testable on a CPU in a second.

## 9. The checkpoint

- One file, `policy.pt`: `config`, `normalizer`, `identity`, `dataset`, `training`, `weights`. A policy and the facts
  that make it meaningful move together — a `.pt` beside a `.json` can be separated by a copy, a rename or an upload,
  silently. **A run writes two of them, and they are named for which epoch they hold.** `policy.pt` is the **best**
  validation epoch, because the loop restores it into the policy and a caller cannot save the wrong one that way;
  `policy_last.pt` is the epoch the run stopped on, written when that is a different one and from the weight set
  `policy.train.fit` hands over through its `snapshot` callback before the restore overwrites it. Before this, the final
  epoch's model existed nowhere once the restore had run — and after a 20,000-step budget the two are different models,
  so an experiment that wants "where it ended" rather than "the best it measured" needs the second file. Both are
  self-contained, so either is evaluated by naming it, and `summary.json` records `checkpoint`, `checkpoint_last`,
  `steps`, `steps_per_epoch` and `steps_requested`.
- `identity` gates a load: the task **spec hash** and the **group list** (`docs/09-policy` §4), the channel names, the
  space, the representation, the chunk size, the control rate and the **camera list**. A mismatch is a
  `CheckpointMismatch` naming the field, not a warning — either one loaded silently produces actions of the right shape
  for the wrong model. An empty recorded hash or group list gates nothing, so an older checkpoint that says less is
  readable rather than unloadable. The camera list is the one *selection* rather than an equality: every camera the
  model reads must be one the run observes, and a run observing more hands it a group to pick its views out of by name
  (§7a).
- **The file says which model it holds.** `model` is a word from `MODEL_POLICIES` — `act` or `dp` — written from the
  policy's own `MODEL_NAME` and dispatched on by `load_policy` through `MODEL_CONFIGS` and `MODEL_BUILDERS`; a name
  nothing implements is a `CheckpointMismatch` rather than a guess at the architecture, because building one model and
  installing another's tensors into it either fails inside a load or fits and answers. This is what makes a second model
  a *file* rather than a change to this module.
- The normalisation statistics are part of the checkpoint, not the dataset: a policy evaluated with different statistics
  is a different function. **They carry the range the demonstrations covered** when they were fitted from a dataset
  (`Normalizer.action_range`, §11a), which is what a sampler that has to bound its own estimate needs; the field is
  optional, so a checkpoint written before it existed is readable rather than unloadable, and a model that needs one
  refuses by name.
- **A checkpoint is self-contained about its encoders too**: which block reads which camera, its model, its input size
  and its statistics are in `config.encoders`, and the weights are in the file like any others, so `load_policy` builds
  with `load_pretrained=False` and never needs the network (§7b). An encoder a later version no longer has is a build
  error naming the block.
- `load_checkpoint` uses `torch.load(weights_only=True)`: a checkpoint is data. A test asserts a file containing a
  pickled callable is refused by default and readable with `weights_only=False`.
- `tools/run_task.py --checkpoint` is the evaluation stage: it loads after the environment is built (the gate needs
  `env.spec.spec_hash()`), wraps the model in a `ModelController`, writes `policy.json` beside the run record, and steps
  like any other controller; `--mode` defaults to `eval` and the action source is `model`.

## 13. The model file

`tools/train_task.py --model-config FILE` takes the architecture from a YAML file instead of flags. The two are refused
together rather than merged: a run that stated the model twice would be a run whose `model.json` could be for a
configuration nobody wrote down. The model's **sensor side** is not a choice between the two spellings — it is stated by
this file and by nothing else, so a run with no model file trains a model with no sensed input at all.

```yaml
model: act                             # reserved: the word that resolves to the class (policy.registry.MODEL_CONFIGS)
chunk_size: 32                         # the class's own field names, not the flags' (--chunk)
hidden_dim: 256
pre_norm: true                         # a field no flag reaches is one a file can state
sensors:                               # one block, whichever model is being built
  cameras: [wrist, scene]              # the list the model reads; no flag states it
  backbone: resnet18
  encoders:
    - {source: wrist, name: timm, model: vit_tiny_patch16_224, pretrained: true}
```

- `policy/config_file.py` is the model tier's half of Module 01's settings-file mechanism (`docs/01-dependencies` §5).
  The rules — a block merged key by key, a list of mappings as one block per entry, an unknown key, a wrong type, a
  setting the class overwrote — are stated there; `tests/policy/test_model_file.py` holds this half.
- **A file speaks the class**, because `model:` resolves through `MODEL_CONFIGS`: the keys are `ACTConfig`'s or
  `DiffusionConfig`'s own, and a setting of the other model is refused by name — the refusal `--diffusion-steps` under
  ACT already gets, one layer up.
- `observation_dim` and `action_dim` are declared with no default on either class, so a file cannot state them: they are
  the dataset's, and the mechanism refuses any setting it has no declared value to type against.
- **The sensor side is one block and this module places it**, because the two classes keep it differently — ACT as four
  flat fields, Diffusion Policy as one `SensorsCfg` — so a file would otherwise be two vocabularies for one statement.
  The block states *which* cameras the model reads and *how* each one is read, and it is the **only** statement of
  either: `tools/train_task.py` has no camera flag and no encoder flag, so the sheet a checkpoint was trained from is
  the sheet that says what it reads. A run with no model file reads no camera, and its log line names the views the
  dataset was holding while it did not.
- Two fields are the run's **unless the file states them**, and they are the two whose flag default is not the class's:
  the horizon (`--chunk` resolves to the dataset's coding chunk) and a diffusion policy's `sample_seed` (the run's
  `--seed`).
- The run records which sheet it read: `model_config` in `model.json` and in the run's own record, beside the model word
  a checkpoint carries (`docs/09-policy` §9).
