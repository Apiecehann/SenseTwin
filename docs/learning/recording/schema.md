# Archive Schema

One-sentence responsibility: state the layout a recording writes, the layout a dataset projects it into, and the one rule that keeps a stored image from existing twice.

The archive is a set of episodes, and a dataset is a *projection* of that archive — never a second collection. That is why the schema is described here as one contract: a conversion may change the space, the action representation and the file format, but it reads the rows the recording already wrote. `collect.py` is the exception in this checkout: it builds a dataset directly from its live episodes and does not write an `.rrd`; the projection rule is the `run_task`/export path.

```mermaid
flowchart LR
  RUN["control steps"] --> REC["recording — rows, frames, diagnostics"]
  REC --> ARCH["archive — one group per episode"]
  ARCH --> PROJ["export — space, representation, chunk"]
  PROJ --> H5["HDF5"]
  PROJ --> ZR["Zarr"]
  PROJ --> LR["LeRobot — video"]
  H5 --> READ["one reader interface"]
  ZR --> READ
  LR --> READ
  READ --> USE["training, replay, evaluation"]
```

## The layout rule

One group per episode, one dataset per channel, and the metadata as JSON attributes. A group per episode means an episode can be read — or opened in `h5ls` — without touching the others; a dataset per channel means a vector is contiguous and can be memory-mapped.

```text
<root>.h5
  attrs: manifest            the whole dataset manifest, as JSON
  meta/                      the same manifest, browsable
  episode_0000/
    observation.state        (T, D_state) float32
    action                   (T, D_action) float32
    timestamp                (T,) float64 seconds
    observation.images.<view>  (T, H, W, 3) uint8, one dataset per recorded view
    observation.sensors/
      <sensor>:<source>/     one group per sensed series
        values               (T, ...) the reading
        timing               (T, 4) float64 the sample's stamp
        pose                 (T, 7) float32 the sensor's camera pose, where it has one
        attrs: spec          JSON: group, source, dtype, shape
    attrs: meta              the episode's single-valued facts, as JSON
```

**State and action names live in the manifest; a sensed group's `spec` is per group.** Which joint each state column is and which action each column is are stated once in the manifest. A sensed group's identity, dtype and shape travel in that group's `spec` attribute, and Zarr additionally writes `names` per state/action array; the manifest does not carry a second sensed-group map.

**A sensed series is addressed by name and source.** `<sensor>:<source>` is how a reader finds the workspace point cloud, a pad's picture, the jaw force and the microphone without the task config that produced them: the group name is the sensor, the suffix is the source it was read from, and the `spec` attribute repeats both plus the dtype and the shape. A dataset therefore carries enough to be interpreted by a consumer that never saw the run.

**Pictures are stored as the renderer's bytes on the `collect` path.** A frame is `(T, H, W, 3)` uint8, which is what a training script wants and what an HDF5 client reads with no image library. `collect.py` writes the live frame it captured; the `run_task` export decodes the frames already stored in its recording (JPEG by default), so that path is not a second render. The cost is size — `23 MB` of pixels for a 30-step, two-view `480x270` episode against a few hundred kilobytes for the LeRobot copy, which is video.

**Compression is a storage decision, not a schema decision.** The `--hdf5-compression` flag controls image datasets; sensed arrays are written with `lzf` today, and a float32 trajectory gains little from a stronger codec while losing the ability to seek. A dataset that outgrows either choice wants chunked storage picked against a real read pattern rather than a default inherited from a template.

**An image is stored once.** Camera and tactile colour frames are declared as `frame` and written through the frame schema; numeric values and metadata are declared as `scalar` and written through the sensed schema. The recorder refuses a frame declaration in its scalar sensor mapping, so one picture cannot land in both. `record_hdr` is the exception that proves the rule: it is a diagnostic product, kept out of `Episode`, `Row`, HDF5, Zarr and LeRobot.

## Tactile keys

`tactile:<pad>` is the visuo-tactile observation on both simulation and hardware. `tactile_depth:<pad>` exists for simulation only — the real pads expose no independent depth — and remains in the archive for compatibility and diagnostics. Both are derived from one simulation read, so enabling depth never renders the gel twice for a control step.

## Reading back

The three readers expose one interface: an episode is state, action, timestamp, channels and images. LeRobot's copy is video rather than raw frames, which is why a byte-for-byte comparison between the HDF5 and LeRobot copies of the same run is a comparison of two different encodings, not of two datasets.

## Failure modes

A `spec` attribute that disagrees with its values makes a series uninterpretable, which is why it is written from the array itself rather than from a second description. A frame declared as a scalar is refused by the recorder. A consumer that hard-codes a group name inherits the task that produced it, which is why the manifest, not the path, is what a reader should resolve.
