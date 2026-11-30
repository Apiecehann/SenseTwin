# 10 Export — recording, forward kinematics, the observation and reading it back

## 6. Recording: where the arrays come from
`export/record.py` is pure numpy and buffers one row list per environment, because environments finish at different
times. The pairing is its meaning: the snapshot taken **before** a step carries the state that step started from, and
the target read **after** it is the target that step applied. `runtime/record.py` is the adapter that reads a built
environment — the only file in the export path that knows the simulator exists — and takes the commanded arm target
from the articulation's own `joint_pos_target`, whatever the action term wrote, not from the term's arithmetic. Reading
it after the step survives the resets inside the step for environments whose episode ended.

**The same row feeds a second sink.** `EpisodeRecorder.attach` hands each step to the run's recording as well
(`docs/11-recording` §1), which is why the read above is the only read. Tool poses are read on **every** run, not
only when the End-Effector space was asked for at collection time: a conversion may ask for that space later.

**One read of the environment is not a dataset column.** The adapter also takes where the scene's own bodies are — the
robot's root and every rigid object's — and hands them on with the same row. They are recorded
(`docs/11-recording` §9) and they are **not** exported: this layer's episode is the robot's state, the actions and the
observation, and a body's world pose is none of the three. It is what lets a recording be *drawn again* without its
physics, so the one consumer is a replayed renderer and not a training set. Taking it in the same read is the point of
the seam: a second read of the environment is a second definition of what a step's state is.

### 6a. Forward kinematics on a scratch state
The End-Effector action is `FK(commanded joint target)`, computed by `deps.fk.ForwardKinematics` through Newton's own
`eval_fk`, which takes the joint coordinates as an **argument** rather than reading them from the live state — so a
scratch `State` from `model.state()` is enough and the physics never sees the query. Deliberately not done: a second
kinematic model, and writing the targets into the live state and the measured values back.

Which model body rows are the articulation's is found by **matching the scratch FK against `body_link_pose_w`**, not by
arithmetic on the scene builder's offsets. Bind fails loudly if no contiguous run of rows reproduces an environment's
link poses. Measured at 4 environments: evaluating FK from the *measured* joints reproduces
`body_link_pose_w` with **maximum position error 0.0 m and maximum quaternion error 0.0**.

The tool point is the **midpoint of the finger link origins**, with the hand's orientation — the point
`hardware.kinematics` uses. Measured at bind: `tool_offset_m` = **0.0584 m**, equal to
`hardware.robots.franka.FRANKA_FINGER_MIDPOINT_HAND_Z` to every digit it is written to.

Everything stays on the device (scratch coordinates refreshed from the live state, targets scattered in with torch
indexing), so a query costs no host synchronisation. Measured on 4 environments x 45 steps at 30 Hz: **11.25
steps/s** with no recording, **11.21** recording joint state alone and **11.15** evaluating forward kinematics every
control step — 0.5 % and 0.9 %, below the run-to-run spread at this width.

The loop cross-checks the number of snapshots taken for an episode against the environment's own step counter: a dataset
whose actions lag its states by one step is an error nothing downstream can see. Measured: **0 disagreements** over the
smoke runs.

### 6b. The observation, and why a dataset without one is untrainable
An episode also carries the **task observation** the controller was handed — `(T, D)`, one block per observation term,
recorded as further state channels after the robot's. The robot's own state is nine numbers (seven arm joints and two
fingers) and says nothing about where the cup is or where it has to go, so a dataset holding only it cannot see the task.
The observation carries **every state group the task declares** — `policy` **17** wide (the robot's own joints and the
command it was given) and `privileged` **16** wide (where the object and the goal are) on move-cup — *beside* the robot
state, because the End-Effector space cannot be computed without the joint positions and a dataset records the task's
observation rather than replacing the robot's. Nothing else chooses it: the task config is where an observation surface
is stated (`docs/02-tasks` §3), so a study that wants a narrower one states it there and a run records the surface its
task was written as. The camera group is not among these even when a run observes one — its frames are recorded as
frames (`docs/11-recording` §4) and a dataset takes them from the recording as pictures (§5).

Measured on a real scene (a random controller, 2 environments, 2 one-second episodes): **10 terms** recorded,
`observation.state` **42** wide instead of 9, and the action vector, the layouts, all three representations and their
round-trip residuals unchanged — those widths are pinned in `tests/integration/test_policy_pipeline.py`, and the block
layout and every representation are pinned bit-for-bit on a synthetic episode in `tests/export/test_observation.py`. The
blocks are per **term** — `policy.joint_pos_rel.0` through `.6` — so a reader can address a term by name
(`--observation privileged.cup_pos_in_base`) or take a whole group by prefix (`--observation policy`).

The recorder **reads** the observation: a manager-based environment computes every group at the end of every step into
`env.obs_buf`, the same tensor `policy.adapter.ModelController` hands a model, so the recorded column and the policy's
column are the same numbers. Only the first step of a process, before any reset, computes a group itself.

## 7. Reading it back
The same three layers are read by `export/readers/`: `read_dataset(path, format)` returns the container
`write_dataset` took, so a training script speaks the exporter's vocabulary — channel names, space, representation,
chunk length — not one file format's. `sniff(path)` recognizes a written dataset from what is in the directory.

The fourth reader is `export/readers/recording.py`, a *source* rather than a file format: it reads a run's recording and
returns the episodes the three layers above take (`docs/11-recording` §7), and attaches an episode's camera frames,
one world per episode, from a recording that kept every world's (`§5`). It is not in the table below: `sniff` must not
mistake a recording for a dataset.

| Reader | Signatures it recognizes |
|---|---|
| `hdf5` | a `.h5` file, or a directory holding exactly one |
| `lerobot` | a directory with `meta/info.json` and the exporter's own `meta/open_scaling_law.json` |
| `zarr` | a directory holding `zarr.json` (v3) or `.zgroup` (v2) |

The manifest is the contract (§5): nothing is passed in and nothing guessed from an array's width — a 9-wide vector
does not say it is seven joints and two fingers.

Measured over 3 formats x 2 combinations (`joint-absolute`, `ee-relative`) and 41 frames at 30 Hz
(`tests/export/test_readers.py`, 23 tests): `read_dataset(write_dataset(d, root, fmt), fmt).to_dict() == d.to_dict()`
and the `state` and `action` arrays bit-identical, per row. **One field cannot be identical and is named:** LeRobot
stores `timestamp` as float32, so its copy of a float64 timestamp survives to **2.781550090258378e-08 s**; HDF5 and Zarr
are exactly equal, and all three hand back float64. A reader that disagrees with the manifest is refused rather than
believed: a truncated column, a `length` that disagrees with the arrays, unparseable Zarr metadata, and a missing array
each raise `ExportError` naming the episode and the disagreement.

The Zarr reader is the library's; what is left is the error contract. A path that is not a store, a store with no
`manifest` attribute, no episode group, an episode missing `action`, and an array whose metadata or chunk cannot be read
each raise `ExportError` naming the file, not a `KeyError` or a JSON traceback. The store's **version is never branched
on** (§5).

An episode's per-episode facts (`success`, and whatever else a recorder attached) are stored by every format: HDF5 in
each group's `meta` attribute, Zarr on each group's own attributes, and LeRobot in
`meta/open_scaling_law_episodes.jsonl` — the exporter's own file, because LeRobot v2.0's `episodes.jsonl` holds a length
and a task and no room for an outcome.

**The facts are also what a dataset can be *selected* on.** One proof would teach by example: a demonstration that
missed the goal shows a model how to miss it, so a training set is usually the successful half of a wave — and an
exactly-sized one is what makes two training sets comparable. `episodes_of` takes `successful_only` and `limit`, and the
two flags that reach it are `--export-successful-only`/`--export-limit N` (`tools/run_task.py`) and
`--successful-only`/`--limit` (`tools/convert_run.py`), which write the same subset of the same recording.

The selection is applied to the closing lines **before** any episode is built, which is the difference between a
selection and a filter: an episode's frames are the expensive half of reading a recording — a two-camera collection of
fifty episodes is tens of gigabytes of `uint8` — so a dataset of the first fifty successful episodes of a ninety-six
episode wave never materialises the forty-six it is not made of. The dataset's provenance records what was chosen
(`selection`: `successful_only`, `limit`, `recorded`, `kept`), because "50 episodes" alone does not say whether the wave
held fifty or ninety-six filtered to fifty; a selection that keeps nothing, or a `--limit` below one, is refused by name
rather than written as a dataset with no rows.
