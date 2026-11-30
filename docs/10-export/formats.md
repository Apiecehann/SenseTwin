# 10 Export — the representation and the file formats

## 4. Layer 2 — the representation
UMI's and LeRobot's definitions, and the reference each action is written against:

| Representation | Reference for the action at step `t` | Recovered by |
|---|---|---|
| `absolute` | none — the target itself | reading it |
| `relative` | the **state at the start of the chunk** | adding that state back |
| `delta` | the **previous action** (the state at `t = 0`) | summing every delta before it |

`relative` is the one with a parameter: **all actions in a chunk share one reference**, so each chunk re-anchors on the
measured state. `--export-chunk` is the chunk length in control steps, and with `chunk_size=1` it degenerates to
`action - state` at every step. `delta`'s reference sequence is `[state_0, action_0, action_1, ...]`: there is no action
before the first.

Two rules decide what may be offset:

* **`COMMAND` channels are carried through unchanged** by all three representations. The gripper's `[-1, 1]` width
  command has a state counterpart in *metres*, so the subtraction is available and meaningless.
* **`ROTATION` blocks are rotated, not subtracted.** The coded form is **three** channels holding
  `log(R_ref^T R_target)`, so an absolute EE action is 7 channels per arm and a relative or delta one is 6. Subtracting
  four quaternion components would be an offset in no space at all.

**Every dataset is decoded as it is built and its residual is written into its own metadata** (`reconstruction`, one
entry per block and unit; angles in rad, else the channel's own unit). Measured on a 2-episode, 90-frame recording of
`OSL-MoveCup-Franka-Warp-v0`, exported every way:

| Combination | Residual |
|---|---|
| `joint` + `absolute` | **0.0** rad |
| `joint` + `relative` (chunk 1) | **5.96e-08** rad |
| `joint` + `delta` | **1.49e-08** rad |
| `ee` + `absolute` | **5.16e-08** rad (rotation), 0.0 m (position) |
| `ee` + `relative` | **2.89e-06** rad (rotation), **2.98e-08** m (position) |
| `ee` + `delta` | **3.92e-06** rad (rotation), **5.96e-08** m (position) |

The joint residuals are one float32 step at a joint angle near 1 rad; `relative`'s is often *exactly* zero — within a
factor of two of each other, `action - state` is exactly representable (Sterbenz). The end-effector rotation residuals
are larger because a float32 quaternion holds a rotation to one ulp at best: the *recorded* tool quaternion has norm
**1.00000038** (3.8e-7 off unit), so a residual of 1e-6 rad is the storage, not the representation.

Measured on a jumpy 2000-step episode at chunk 8 (`tests/export/test_layers.py`): `delta` reads **3.576e-07 rad** at 20
steps against **4.053e-06** at 2000, **11.3x** larger, while `relative` reads **2.384e-07** at both lengths.

**The instrument's own precision is part of the measurement.** Three numbers fix what a residual may be read as:

* an **unnormalised** quaternion comparison reports **6.905e-04 rad** for a bit-identical pair: `|q|^2` of a float32 unit
  quaternion is one ulp below 1, and `2 * arccos(|q1 . q2|)` turns that into an angle;
* normalising **in float32** still leaves the rounding in the answer — norm 1.00000038 reads as
  **9.766e-04 rad** against itself — so both sides are cast to float64 first;
* a synthetic round trip cannot see a log map that is wrong by a *factor*: a near-identity rotation's doubled angle
  rounds to zero, so the path is checked against a real recording too.

The log map is `atan2(|skew| / 2, (tr - 1) / 2)` rather than `acos((tr - 1) / 2)`: the trace alone rounds `cos` to 1
below about **2e-8 rad**, where the rotation vector comes back as zero. Measured by round-tripping `quat_to_matrix`
through `rotation_vector`: **0.0** error at 1e-12, 1e-9, 1e-6 and 0.2 rad, **2.2e-19** at 1e-3, **1.1e-16** at 1.0,
**4.4e-16** at 3.0, and **1.18e-9** at pi - 1e-9 rad, the worst case, where the axis has to be read out of `R + I`
instead of the skew part.

## 5. Layer 3 — the file formats
One writer per format behind `DatasetWriter` (`export/interfaces.py`); a format's library is imported **inside** `write`,
never at import time, so a missing one names the package. `WRITERS` is the registry; `sorted(WRITERS)` is what the
command line offers.

| Format | Written | Layout |
|---|---|---|
| `hdf5` | `<robot>.h5`, one file | a group per episode, a dataset per channel, **`observation.images.<view>`** as `(T, H, W, 3)` uint8, the manifest as a JSON attribute |
| `lerobot` | a directory | parquet chunks under `data/chunk-000/`, **videos** under `videos/chunk-000/observation.images.<view>/`, plus `meta/{info,tasks,episodes,stats}.json[l]` and the exporter's own `open_scaling_law*.json[l]` |
| `zarr` | a directory | a Zarr v3 hierarchy written by the `zarr` package, one chunk per array, uncompressed, with the same `observation.images.<view>` arrays |

**All three carry pictures, and they store them two different ways.** LeRobot writes one mp4 per view per episode;
HDF5 and Zarr store the renderer's own `(T, H, W, 3)` uint8 bytes under `observation.images.<view>` — the same key
LeRobot gives the feature, so a training script moving between the copies does not learn a second name for one picture.
The bytes are the point of the second pair: a copy that re-encoded them would be a second lossy hop on frames the
recording already paid one for, and a study that measures a model's pixels wants the pixels the renderer produced. It
costs disk — a 30-step episode of two 480x270 views is 23 MB against the mp4 copy's few hundred kilobytes — and `h5ls`
reads it with no image library.

`carries_videos` on `DatasetWriter` is still the capability a conversion asks, and `write_dataset` still **refuses** a
dataset that carries frames into a writer that cannot hold them, naming `Dataset.without_videos()` rather than dropping
them. A copy made without the frames says so in its own manifest. `info.json` counts the LeRobot copy's
(`total_videos`), declares each view's `dtype: "video"`, frame size and rate, and a `videos/` file absent where the
metadata declares it is refused by the reader. Decoding costs one codec hop — a mean of **1.4 of 255** per pixel on a
rendered frame — while the HDF5 and Zarr copies are exact, byte for byte.

**Every copy of a dataset a model can read pictures from.** A model file's `sensors.cameras` selects the frames by view
name (`policy.data.frames_from`), which reads whichever copy it was handed; a dataset converted *without* the frames is
refused by name when a camera is selected (`docs/09-policy` §7a). A dataset's frames are its episodes' own, read per
batch.

Measured on a real 64-episode, 25,760-frame collection of this task, 36 state channels and 8 action channels
(`tools/diag_formats.py` over the dataset in `runs/<task>/<run>/datasets/joint-absolute/hdf5`):

| Format | Files | Bytes | Round trip |
|---|---|---|---|
| `hdf5` | 1 | 4,895,936 | identical |
| `lerobot` | 70 | 5,521,690 | identical |
| `zarr` | 449 | 4,955,923 | identical |

An episode is the unit each format is chunked by: Zarr's one-chunk-per-array rule costs **7 files per episode** — a
`zarr.json` per group and per array, plus three chunks — and 449 for the collection, against HDF5's one file.
`round_trip_identical` is `read_dataset(write_dataset(d, root, fmt), fmt)` compared to `d` row by row.

**HDF5** follows the robotics convention: episode group, contiguous per-channel datasets, no compression — a chunk
equals the array and can be memory-mapped.

**LeRobot** implements the **v2.0 layout**, saying which subset: `meta/info.json` with `codebase_version`, `fps`,
`total_episodes`/`total_frames`/`total_videos` and a `features` block carrying `dtype`, `shape`, one `names` entry per
channel and a `video_info` block per camera; `meta/tasks.jsonl` and `meta/episodes.jsonl`, one line per task and per
episode; `meta/stats.json`, over every frame. No `episodes_stats.jsonl` (v2.1). The two vector columns are **fixed-size**
lists rather than v2.0's variable-length ones: both read identically and the fixed-size form states the dimension in the
file. Verified by reading the parquet and videos back through **pyarrow** and **imageio**, not against an installed
`lerobot` (absent here).

**Zarr** is written and read by the **`zarr` package**, a declared dependency (`docs/01-dependencies` §10); this
repository states only what the format leaves open: **one chunk per array** (`chunks=shape`, because an episode is the
unit a training script takes), **no compression** (`compressors=None`, so a chunk is the array's own bytes in C order
and needs no codec), and the metadata as attributes on the group it belongs to. A new store is **v3**, the package's
default: no version is passed. v3 replaced v2's `.zgroup`/`.zarray`/`.zattrs` documents with one `zarr.json` per node
and changed the chunk key; a **v2** store still opens through the same reader (§7), pinned by a test that writes the v2
layout through the library's own v2 mode. The *package*
version is held at the 3.1 line for a reason outside Zarr: `isaaclab` requires `typing_extensions==4.12.2` exactly, and
zarr 3.2.0's floor on that package passes it.

The manifest — robot, space, representation, chunk size, fps, per-channel names, the round-trip residual, the source
run — is stored in **every** format under its own convention (§7).

### 5.1 Sensed-array HDF5 extension

HDF5 additionally stores `observation.sensors/<group:source>/` with
`values` (T,H,W,C), `timing` (T,4) and acquisition `pose` (T,7).
Each source carries the same JSON spec as the recording, including units,
coordinates and lens. `export.sensors.SensorSeries` validates lengths,
shapes, finite values and causal times on construction and reading.
These arrays are policy inputs independent of display videos.
LeRobot and Zarr currently reject datasets carrying this extension.
