# 11 Recording — reading it back, and the conversion

## 6. Reading it back: what the SDK does that a reader has to know
Measured on rerun **0.37.2**:

* **An entity arrives as several chunks**, splitting where a timeline's values stop being sorted, so every entity is
  merged and sorted by step rather than assumed to be one batch in order. The reader
  gathers each entity's chunks, concatenates once and sorts only when their steps are
  not already increasing. It releases those chunks as each entity is assembled, avoiding
  repeated copies of the accumulated run. Numeric rows and byte payloads share the
  same ordering (tests/recording/test_chunk_merging.py). Two rows at one step is
  refused, including duplicates that arrive in non-adjacent chunks.
* **An index column cannot be turned into a Python datetime here.** `RecordBatch.to_pydict` raises on the nanosecond
  `log_time` column without `pandas` (not installed), so columns are read one at a time by name and only `step` and
  `sim_time` are touched.
* **A buffer comes back as raw bytes whatever it holds** — a JPEG blob, `height * width * 3` raw pixels, or
  `height * width * 4` depth. The format component declares the size, the archetype declares the dtype.
* Binary image/depth payloads are copied from Arrow uint8 buffers directly; decoding must not materialize one Python integer per byte. Nested component wrappers and sliced buffers preserve the exact stored byte sequence.
* **The reader is an experimental API.** `rerun.experimental.RrdReader` is the only way into a file from Python in this
  version — there is no `rerun.data` — and the SDK surface is four calls, in `recording/reader_sdk.py`.
* **Entity paths come back with a leading slash.** The schema writes `run/schema`; the file reports `/run/schema`.
* **A file with no footer is called legacy.** `RecordingStream.save` alone does not write one — the footer comes from
  `flush` then `disconnect` — so closing is explicit, and a manifest exists only for a complete file. Reading one falls
  back to streaming it whole, a repair path rather than a supported one.
* **The SDK streams chunks; the project handle materializes aligned rows.** Numeric arrays and encoded
  camera payloads are assembled when read_recording returns. JPEG decoding is deferred until a frame is requested.
  Read cost depends on chunk count, row count and channel width; a short recording does not characterize a full task.

The reader refuses a file rather than guessing: no schema document, a channel short of a step, a step gap, a duplicate
step, a width the schema disagrees with, and a frame stored the other way than declared each raise `RecordingError`
naming the entity and the disagreement.

## 7. The conversion
**A dataset is a reading of a recording.** `export/readers/recording.py` takes what §6 read back and hands the export
layer the episodes it has always taken, so nothing below that line knows a recording exists:

* **An episode's rows are the rows it counted** (§5): the closing line's environment, length and end step fix them, and
  `episodes/row` names each row's index within its episode. A length that did not line up would put another episode's
  rows at the start of this one. Rows no episode claims are dropped and **counted** (`orphan_rows`).
* **The dataset's provenance is the recording's own identity**: the run annotates the file with its task spec hash and
  observation groups once the environment exists (`run/spec`), so a dataset converted by hand and one written during the
  run are the same, down to the field a checkpoint gates on.
* **And with where its environments were.** The same document states `env_origins` — one world position per environment
  [m] — because a camera fixed in the world is a child of the *environment* (`hardware.sensors.camera.camera_prim_path`)
  while every recorded pose is a world pose, so a reader projecting one into the other cannot recover the offset from
  anything else in the file (`docs/07-visualization` §13). Measured on a four-environment collect at 2.5 m spacing —
  projecting the same recorded trial through the same mount with and without the offset — the trail lands at
  v = 736..772 px on a **270-px** frame instead of v = 61..70: a picture of nothing, with nothing in it to say why. It
  is a *run* fact and not a schema field, so an older recording simply does not state it, and a reader says so rather
  than assuming zero.
* **The same rows through memory and through the file make the same dataset**
  (`tests/export/test_recording_reader.py`, no simulator): both paths are fed the same `BatchStep`s and the `Dataset`s
  agree on every state, action, timestamp, layout, task and residual; only the provenance differs.
* `tools/run_task.py --export` converts its own recording when the loop ends, reading the file **once** for all 18
  combinations; `tools/convert_run.py` converts any recording afterwards — another space, representation or format,
  with no simulator and no GPU. Measured on a 2-episode, 300-row recording: a conversion is one read (§6)
  plus the export layers' work.
* **A conversion carries the frames only when the format can hold them** (`docs/10-export` §5): an episode's frames
  come from **its own** environment, which is why `--video-env all` exists (§4) and why asking for pictures from a
  one-world recording is refused by name.

* **The recording is a file, opened afterwards.** A recording is a file; a viewer is opened on it afterwards
  (`rerun <run>/recording.rrd`). Nothing is live-streamed to a running viewer and no layout (a rerun blueprint) is
  stored with the data.
* **One encoding per recording.** The switch is the recorder's, so a run is all JPEG or all raw; per-view encodings
  would be a schema field per camera and nothing yet needs one.
* **The file holds numbers and frames.** The recording holds the robot's numbers and the cameras' frames, not meshes,
  link transforms or a pinhole per camera. `--view rerun` still records Newton's scene to its own `view.rrd` through the
  simulator's own visualizer, and the two files are not merged.
* **A dataset is given videos, not the frames themselves.** Turning episodes into a LeRobot dataset — including its
  `videos/` — is `docs/10-export`'s job, so no video lives inside the recording; a video *file* is what
  `tools/video_from_recording.py` derives afterwards.
* **Every row a run wrote is in the file**, including the rows no episode claimed, so a conversion filters and resamples
  nothing; both the manifest and the converted dataset say how many rows there were.
