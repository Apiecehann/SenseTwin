# 11 Recording — the archive, the schema, and a row per step

## 1. One file per run, and it is the archive
```
   env -> rows (08 runtime/record.py) -> recording.rrd (11) -> episodes -> dataset (10)
                                                |
                                                +-> the viewer, and any later analysis
```
Three pieces, each with one job. `recording/schema.py` is the *vocabulary*: entity paths, column meanings, and the
schema document a file carries so a reader describes the file from the file — pure, no SDK, no simulator, so a recorder
and a reader agreeing is checkable in milliseconds. `recording/recorder.py` writes, `recording/reader.py` reads, and
`export/readers/recording.py` turns what was read into the export layer's episodes (it lives in `export`, §7).

**The recorder is fed, it does not reach.** It is handed the export layer's own step container
(`export.record.BatchStep`) once per control step, so exactly one place in the repository reads an environment
(`runtime/record.py`, `docs/10-export` §6) and two sinks take what it reads: the in-memory episode buffer and the
recording. The buffer is still filled — the run checks an episode's length against the environment's own step count
with it — but a dataset is built from the file (§7).

**Every run writes one, and the frames are the part a mode decides.** `tools/run_task.py` builds the episode recorder,
attaches it (`EpisodeRecorder.attach`) and closes it in a `finally`, so a run that fails halfway still has a recording
of what happened. `--mode` decides one thing: whether the cameras' frames join it (`tools.run_task.records_frames` — on
for `collect` and `eval`, off for `smoke`, `--video`/`--no-video` either way). `--video-encoding` chooses how those
frames are stored (§4) and `--video-env` whose world they are. `run.json` says what the recording will hold, and
`recording.json` is the manifest of what it did hold.

## 2. The schema is an interface, so it is stated once
Every per-step channel, its width, and what its columns are:

| Entity path | Shape per row | Meaning |
|---|---|---|
| `robot/state/joint_position` | `(E, J)` | measured arm joint positions [rad], arm-major |
| `robot/state/gripper_position` | `(E, G)` | raw gripper joint coordinates (Panda [m], Robotiq drivers [rad]) |
| `robot/state/ee_pose` | `(E, A*7)` | measured tool poses, position then `xyzw` per arm |
| `robot/action/joint_targets` | `(E, J)` | commanded arm joint targets [rad], the **resolved** target |
| `robot/action/gripper` | `(E, C)` | commanded gripper channels [-1, 1] |
| `robot/action/ee_pose` | `(E, A*7)` | tool poses of the commanded targets, from forward kinematics |
| `observation/<term>` | `(E, w)` | one entity per observation **term**, named as the task names it |
| `scene/<body>/pose` | `(E, 7)` | world pose of one body of the scene: position [m] then `xyzw`, root link |
| `scene/<body>/joint_position` | `(E, J_body)` | all named articulation coordinates, including passive joints; schema 2 |
| `episodes/row` | `(E,)` | this row's index within its episode |
| `episodes/event` | `(K,)` | one JSON object per episode closed at this step |
| `cameras/<view>/image` | one frame | the recorded environment's colour frame |
| `cameras/<view>/depth` | one plane | the recorded environment's depth, metres, float32 |

`run/schema` and `run/identity` are static text: the schema above as JSON, and the run's own description. The two pose
channels exist only when forward kinematics was asked for, so a recording says by its channel list whether the
End-Effector space can be built from it.

**The scene's own bodies are recorded beside the robot's**, one channel per body — the robot's root and every rigid
object's — because that is what makes the geometry of a run replayable without its physics (§9). They are *discovered*
from the built scene rather than declared, which is the opposite of how an observation group is chosen: a group list is
the study's independent variable, while "which bodies the scene holds" is a fact about the scene that a hand-written
list can only get wrong, and the failure that matters is a *missing* body. Their role is neither `state` nor
`observation`, so the export layer reads past them: a dataset takes the robot's state, the actions and the observation,
and a replayed *renderer* is what takes these.

**A view's entry states the lens its frames were drawn through** (`CameraSpec.lens`: the projection mode, focal length,
principal point, distortion; `docs/04-hardware` §4). A picture cannot say which projection it is, so this is where
that answer lives — it lets a recorded frame be re-projected (`docs/07-visualization` §8) and tells a fisheye
recording from a pinhole one. It is written from the camera entries the *task* declared, **including whatever the run
asked for** (each entry's own lens fields with the run-wide `SensorsCfg.projection`/`fov_deg` folded under them, resolved
in the same call the cameras were built from), not from whatever tool happened to be running: the file's claim is
checkable against the tier. **The names come from those entries too** — `SensorsCfg.views` is the camera entries' names
in panel order — and the task's manifest records what each one stated: `metadata["camera_mounts"]` carries every field of
each entry, **15 keys** with `renderer` and `clipping_range` among them (`tasks.spec.stated_mount`,
`tests/tasks/test_cube_plate_spec.py`), so a reader of a dataset can rebuild the camera that drew it without the sheet
that configured it (`tools/track_from_recording.py`). The recording keeps the *resolved* lens beside the frames, because
that is what a re-projection needs and what a picture cannot say (`docs/07-visualization` §13). A view
with no entry declares no lens (what an older file reads as), and an undeclared lens is never inferred — a reprojection
of such frames is refused by name, and a lens naming a view the recording keeps no frames of (a run with `--no-video`
still knows every camera's lens) is refused where the schema is built.

Two timelines: `step` (the control step, shared by every environment because a vectorised run steps them together) and
`sim_time` (the same row's simulated seconds). Nothing else is a timeline: the step-within-an-episode is a *column*
(`episodes/row`), because an index that restarts every episode is not sorted, and rerun splits a chunk when a timeline's
values stop being sorted — measured, on a four-row probe, as one entity arriving as two chunks (1 row and 3 rows)
instead of one.

## 3. A step is a row
One control step writes one row per channel, holding **every** environment's value flattened environment-major, so a
channel reads back as `(rows, environments, width)` and one environment's episode is a slice of the first two axes. The
recorder's own counter *is* the step index: `log_row` writes at it and every other call that logs at a step — frames, an
episode's closing — reads it back, so a frame cannot land one step from the state it belongs to. A row whose environment
count or channel width disagrees with the schema is refused *before* anything is written, and a refused row is not a row
(`recorder.index` does not move).

Values cross as float64 because rerun's scalar component is a double: a float32 joint angle widens exactly, and the
reader hands back the bits that were recorded. Measured: every channel of a five-row, three-environment recording comes
back **bit-identical** (`np.testing.assert_array_equal`, not a tolerance).

### 3.1 Timestamped sensed arrays

An opted-in multimodal run declares `RunSchema.sensors` before collecting.
For each `group:source`, `sensors/<group>/<source>/values` stores the declared
array flattened per environment; `timing` stores acquisition, availability,
decision seconds and sample validity; `pose` stores the acquisition camera
pose. Array shape, dtype, units, coordinate frame, source, privilege and lens
are explicit schema fields. The original RGB image stream remains available.
All environments are recorded. `log_sensed` requires every declared source
once per row, rejects missing/wrong-shaped/non-finite values and future data,
and refuses to advance or close a row lacking these streams.
