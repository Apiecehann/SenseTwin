# 09 Policy — the two words, the contract, the wrapper and the traps

## 1. Two words, kept apart

- A **policy** is a model: weights, an observation contract, an action chunk; a **controller** (Module 06) is what a run
  steps an environment with. They meet only in `policy.adapter.ModelController`.
- The observation group named `policy` is the set a policy is trained on; choosing that set is this study's independent
  variable.
- A plan document names a controller and cannot name a model (`TaskSlot.controller`): a model is built, wrapped, then
  handed over, so a run cannot report a checkpoint it never loaded.
- The vocabulary is `MODEL_POLICIES = ("act", "dp", "pi05")`: ACT (action chunking with a transformer), Diffusion
  Policy (a denoiser over the horizon — the published convolutional U-Net or a transformer, named by the configuration,
  §11c) and pi0.5 (a VLA). `MODEL_BUILDERS` and `MODEL_CONFIGS` have two entries each, and a test keeps the vocabulary,
  the builders and the configurations agreeing in both directions.
- A model **declares its own name** (`MODEL_NAME`): the checkpoint writer stores it and `load_policy` builds what the
  file says, so a file has one architecture rather than the one that existed when the format was written. A policy that
  declares no name is refused by the writer rather than guessed at by a loader.
- `build_model("pi05")` raises rather than returning a stand-in.
- A trained policy is reached by `policy.checkpoint.load_policy`, not `build_model` — building is for a model that does
  not exist yet, loading for one that does, and only a load is checked against its target.

## 2. The contract

- `ModelPolicy` (`policy/interfaces.py`) is a `@runtime_checkable` protocol: `act(observation) -> chunk` and
  `reset(env_ids=None)`. A plain object with those two methods is a model (`ACTPolicy` inherits nothing), and a test
  asserts the match and that a bare `object()` is not one.
- The observation maps a **task-spec group name** to a `(num_envs, dim)` tensor on the environment's device:
  `{"policy": (num_envs, 17)}`, plus `{"privileged": (num_envs, 16)}` for a model trained with it. Naming the group lets
  one model train on one group and another on two, neither knowing about the task — and the split is a claim about the
  *robot*: `policy` is the encoders and the task's instruction, `privileged` is where the object is, which a camera
  policy has to see rather than be told.
- Beside that vector a model may read **sensed arrays**, one per observation group and keyed by the group's name —
  `{"camera": (num_envs, views, height, width, 3)}` for the only kind a run fills today. They are handed over only to a
  model whose configuration reads that group, a group it reads that did not arrive is refused with the shape it should
  have had, and one it does not read is refused rather than ignored (`policy.encoders.sensed_arrays`). The arrays are the
  renderer's own layout, prepared by the block that reads them, so the contract fixes the grouping and not the pixels
  (§12).
- **What a model is handed is the channels it was trained on**, selected by name out of those groups. A group is what a
  run publishes and a model reads a selection of it: a checkpoint records its own channels (`observation_names`, e.g.
  `policy.joint_pos_rel.3`) and the controller narrows each row to them, in the model's own column order. The names come
  from one function, `tasks.spec.observation_channel_names`, which is the same one the recorder names a dataset's columns
  with — so "the channels this dataset was trained on" and "the channels this run publishes" are one vocabulary rather
  than two that agree by hand. Selecting by name is also what makes a *reordered* group visible: two orders of the same
  channels are one width, and only the names say which column is which.
- The action is a **chunk**, `(num_envs, chunk_size, action_dim)`, where `chunk_size` is how many control steps the
  model speaks for; a single-step model is a chunk of `1`, not a special case.
- `as_action_chunk(actions, num_envs=..., action_dim=...)` promotes `(num_envs, action_dim)` and refuses any other
  shape by name, quoting both — a transposed chunk still steps the environment and still produces curves.
- A chunk length belongs to the model, not the call: a model answering a different length on its second plan is
  refused.
- The **group list is part of a model's identity**, not a run-time choice: it is the order of the model's input
  channels, so a checkpoint records it (`policy.checkpoint.CheckpointIdentity`) and a run declaring a different list is
  refused.

## 3. The wrapper

- `ModelController(model, groups=("policy",))` is a controller: it reads the declared groups, replays the chunk **open
  loop**, and asks the model again when the chunk runs out, so the replanning rate is the model's horizon, not a runtime
  scheduler. A chunk of `1` re-plans on every control step.
- The model is always asked for the **whole batch** and only the stale rows are kept, the same bargain
  `runtime.instance` makes — a slot's slice costs a second tensor expression, not a second call.
- A **reset marks only the environments it names**, forwarded to the model: a chunk computed before a reset describes a
  layout that no longer exists, while the other environments' chunks stay valid.
- The controller declares `resets_per_environment = True`: the runtime tells a controller about a slice only when it says
  it can honour one, so a controller whose state is one schedule shared by every environment — the scripted expert's
  phase plan — leaves the flag unset. The plan runner and `run_task.py` read the flag; `control/base.py` says why it is
  an attribute, not a method.
- The row it emits is in the **environment's action channel** while the model's answer is in the dataset's units, so the
  controller converts on the way out (`policy.actions`): a joint-space dataset's arm block is the *resolved* joint target
  and the term codes it (`target = offset + scale * a`), while the gripper's recorded value is its channel and nothing is
  undone. Which map applies is the **dataset's** business, not the environment's — a checkpoint records its space and
  representation — and a model whose actions are tool poses or offsets is refused by name rather than served into a
  channel it does not describe. A model that declares no space at all is served verbatim, which is what this module's
  own controllers emit.
- Measured, against a fake model: seven control steps of a three-step model cost three forward passes (`plans`), a
  partial reset re-plans its rows and leaves the others mid-chunk, and an unknown group fails before the model runs.
- The group list is this study's independent variable, so it is an argument, not a discovery: an undeclared group is
  never computed, and an empty list is refused at construction.
- The wrapper satisfies `control.Controller` **structurally** — `isinstance(ModelController(model), Controller)` is
  asserted by a test, not a base class, which keeps `control` free of any model import.
- `tests/integration/test_model_policy_runs.py` pins what a fake cannot: a real warp environment publishing `policy`
  `(2, 17)` and `privileged` `(2, 16)` to a model, its answer coming back as actions the physics accepts.

## 4. The traps already known

- `obs_groups` keys are algorithmic sets (`actor`, `critic`, `student`, `teacher`, `rnd_state`), values are environment
  group names (`policy` 17, `privileged` 16): `{"actor": ["policy"], "critic": ["policy", "privileged"]}`. A wrong
  mapping warns and falls back to a same-named group instead of raising, so it trains on the wrong vector. Upstream's RL
  runner, unused here; the mapping is the shape a later RL stage would copy.
- Runner cfg fields `MISSING` by default: `num_steps_per_env`, `max_iterations`, `obs_groups`, `experiment_name`.
- **A term-selected observation is trainable *and* runnable; it used to be trainable only.** A run hands a model the
  channels its checkpoint names, so `--observation policy.joint_pos_rel --observation policy.side_command` trains and
  evaluates the same seventeen columns. Before that it was a known trap: the run handed the model whole groups, a
  17-channel model was refused by its own width check against a 27-channel row, and the only way to run one was to give
  the task a group of that width. The lesson is the width check's: a shape can refuse a *size* and cannot refuse an
  *order*.
- **The demonstrations and the evaluation come off the same plant, and the task declares it.** They did not: the
  scripted expert — the only controller that solves this task — needs stiff differential-IK gains, a collection
  inherited `robot_scripted_pd = True` to get them, and that flag was *also* a weightless arm. Measured on the cube
  task, the same expert places the cube in **8 of 8** layouts on the compensated arm and **0 of 8** on an arm that
  carries its weight. Two rows of measurement later, the arm the task ships is the **stiff** one with the weight
  **kept** (`tasks.cfg.robot_high_pd`, one field, no controller's choice): the same command on the same eight seeds
  solved only **5, 0 and 0 of 8** on upstream's soft 80/4 arm, whose grip has no margin against the solver's own
  run-to-run variation (`docs/09-policy` §10's "19, 16, 17, 18 and 0 of 20"), while the stiff arm solved **8 of 8**
  three times running and **50 of 52** over a 32-environment collection. On a hundred evaluation layouts (seeds
  21..120) the expert takes **96** and an 8,000-step ACT trained on 50 of those demonstrations takes **22** — against
  the reference framework's **18 of 100** on its own insertion task at the same budget. `policy.train.evaluate`'s
  offline action error (0.04786 here) is the instrument for the rest.
- **The task spec hash does not cover the plant**, so a dataset or a checkpoint has to say which arm it came from:
  `tools/run_task.py` records it in the run's own identity (`tasks.kit.plant_name`) and `tools/convert_run.py` carries
  that record into the dataset. The weightless arm is still reachable as a *diagnostic* — `robot_gravity_compensated`
  in a config file — and a collection on it is not a collection of this task.
- **A checkpoint is looked up by task spec hash.** `env.spec.spec_hash()` covers the observation terms, the success
  predicate, the MDP, and the **manifest's metadata** — the camera views and lenses a collection was drawn with, and the
  appearance a run stated (`docs/02-tasks` §10) — so a task changed in any of those ways will not silently keep an old
  policy's weights, and two collections drawn differently do not look like one.

## 5. How an observation ladder is expressed

- One model per observation set, and the set is named in three places a run cannot contradict: the **dataset** records
  the columns (`docs/10-export` §6b), the **training stage** selects them by name (`--observation policy`,
  `privileged.cup_pos_in_base`), and the **checkpoint records the selection**, which the run reads back to hand the model
  exactly those columns. `--policy-groups` narrows the groups a run *computes*; the channels within them come from the
  checkpoint.
- Two arms of the ladder differ in one argument, otherwise the same run on the same layouts; the dataset does not change
  between arms, the name does.
- The environment's groups are fixed per task (`policy`, `privileged`), so the ladder moves by *which* of them a model
  is handed, by *which of their terms*, and, later, by adding sensors to a group in the task config
  (`docs/04-hardware`).
- A group a model was not trained on is a different checkpoint, not the same one given less: the observation vector's
  dimensions change with the group. `--observation` with several keys concatenates them in the order given, which is the
  model's input order.
