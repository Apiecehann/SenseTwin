## 12. The sensor side: what a model reads besides state

A model's input is two things: the **observation vector** — the groups whose channels are concatenated, whatever their
kind — and the **sensed arrays**, which are read by an encoder per input and mixed into the network rather than
concatenated. The runtime fills RGB, metric depth/mask and visible point-cloud/mask arrays, each in its declared group. The
words are kept apart on purpose, because the layer that was wrong once was the model tier:

| Word | What it is | Where |
|---|---|---|
| **sensor** | the role: something whose data a model reads as an array | this document, `policy/encoders.py` |
| **camera** | a kind of sensor, and the device that renders it | `hardware/sensors/camera.py`, `docs/04-hardware` |
| **group** | the observation group an array arrives in | `docs/02-tasks` §3.5, `tasks.cfg.SensorsCfg.observation()` |
| **view** | one camera's name inside the camera group | `tasks.cfg.SensorsCfg.views`, `policy.encoders.SensorsCfg.cameras` |

A camera is hardware and its frames are a task's observation (`docs/README.md`); what a *model* does with them is this
tier's, and the camera's name in a recording (`camera_wrist`), in an export (`observation.images.<view>`, LeRobot's own
key) and in a model file (`sensors: {cameras: [wrist]}`) is a data name and does not change with this vocabulary.

**The sensor side of a configuration is one object** (`policy.encoders.SensorsCfg`), and each model holds one:

- `cameras` — the camera views, in axis order. The **shorthand** for the camera group's inputs, kept because the camera
  group is the one a task, a dataset and a run all describe the same way (`docs/10-export` §5);
- `backbone`/`pretrained` — the block and weights behind a camera view that names no encoder of its own;
- `encoders` — one `EncoderCfg` per sensed input a model **states**, and each names two things: the `source` (its name
  inside its group — a camera view, later a pad) and the `group` it arrives in (`CAMERA_GROUP`, i.e. `"camera"`, when
  nothing is said). This is the seam: a second kind of sensor is an entry here, not a second input path.

`effective_encoders()` is one entry per sensed input — the camera group's first, then every other group in the order the
entries state — and it is what both models build their blocks from. `sensor_groups()`, `inputs(group)` and
`channels(group)` are the same fact asked per group, and `encoder_summary()` prints it as `wrist=resnet:resnet18` or
`tactile:pad=conv:my_block`.

**What a model is handed is `sensed`: one array per group, keyed by the group's name.** Not one frame tensor, because a
tactile pad is not a colour frame: each group's array is `(batch, inputs, height, width, channels)` — the renderer's own
layout, one entry per input of that group and the channels that group's blocks read — and `policy.encoders.sensed_arrays`
is the one place it is checked (`policy/base.py`). A group the configuration does not read is refused by name rather than
ignored, and a group it reads that did not arrive is refused with the shape it should have had. Both models then iterate
the groups: ACT appends one memory group per input (`ACT.attention_groups` names them `group:input`, so a camera is
`camera:wrist` exactly as before), and Diffusion Policy mean-pools each input's cells into its condition vector
(§11).

The three producers of a sensed array are the runtime, the training loop and an analysis, and each one wraps what it
already had: `policy.adapter.ModelController.sensed` reshapes declared image groups and selects sources by name,
`policy.data.Batch.sensed` merges the training batch's declared sensor groups, and `policy.attribution` passes
`{"camera": frames}` on the call the runtime makes.

**Camera is a kind, and the rules that are the camera kind's are stated as such.** The camera observation group carries
three channels per pixel (`tasks.mdp.cameras`), so a camera-group block that declares another count is refused where the
frames would arrive; a block in another group states its own count and nothing assumes what it is. What a group's inputs
*must* agree on is the channel count *within* that group, because a group's inputs arrive as one tensor.

**What a tactile sensor would need, named.** `ObservationKind.TACTILE` is already in the task vocabulary
(`tasks.spec` §2), and the five places a second kind lands are:

0. a **kind in the registry** (`docs/02-tasks` §13): a row saying which scene field an entry becomes, which roles it
   offers and what Newton config it builds, so a task config names `kind: tactile` and states its grid — an entry is
   data, and this is the only place a new kind is code. **Everything under the row is now built and measured**
   (`docs/04-hardware` §14): a pad asset loads, a Newton soft body deforms under a press, and a ray cast draws it. What
   is missing is the row itself and the publisher that hands a live sensor the coupled manager's particles — §14.5 names
   both;
1. a **task** term that publishes the pad as its own observation group, with a shape the group declares — the camera
   group declares `image_shape`, and a tactile group would declare its own grid the same way (`tasks/spec.py`,
   `docs/02-tasks` §3.5);
2. a **recorded stream** and a **dataset field** for it, the way `recording.schema.CameraSpec` carries one view
   (`docs/11-recording`, `docs/10-export`). LeRobot has no key for a taxel grid, so a tactile dataset would be the HDF5
   or Zarr layer rather than the video one;
3. a **block** in this tier — `EncoderBlock` already reads its own channel count, its own statistics and its own input
   size, so a convolutional pad reader is a block like any other, named `module.path:Attribute` or registered;
4. an **entry** in a model's configuration: `EncoderCfg(group="tactile", source="pad", name=..., in_chans=n,
   model=...)`, with `mean`/`std` of that length in the block.

Nothing else in the model tier changes: `sensor_groups()`, the input check, the memory groups, the condition vector and
the checkpoint's `sensors` record are already per group, and `tests/policy/test_encoders.py` exercises a two-group
configuration (one camera view and one eight-channel field read by a block written in the test) through a real build.

**Scope.** No tactile encoder or tactile-policy rollout is claimed here. The adapter accepts
the declared per-source pixel shape and channel count, and refuses required groups
or sources that are absent. Non-RGB geometry is described below.

### 12.1 Metric depth and point-cloud inputs

The HDF5 sensed streams populate the existing per-group encoder interface.
Depth is a two-channel metric/mask array and point clouds a four-channel
XYZ/mask array. `MetricEncoder` in `policy/metric_encoder.py` is selected by
its import name; it keeps metric units, applies declared per-channel mean/std
and uses convolutional spatial tokens. Training and live inference call the
same encoder preprocessing. No pretrained RGB normalization is inferred.
Required streams, sources, shapes and sample validity are checked before a
batch is formed; a missing modality cannot become a state-only model.
