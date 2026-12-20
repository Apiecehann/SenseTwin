# Replay Audio Observation Archive

One-sentence responsibility: define the replay-audio sidecar layout and the bounded read contract that keeps archive metadata and memory independent of episode length.

The sidecar stores fixed scene metadata separately from time-ordered records and continuous audio fields. Each nonempty 48 kHz audio field owns one `ZIP_STORED` NPY member under `streams/`. Its NPY header describes the complete field shape and dtype; chunk bytes follow in C order. The writer consumes `(field, chunk index, flat C-order samples)` inputs in field/chunk order, writes each chunk directly into that member, and creates no member per block. A chunk contains at most `STREAM_BLOCK_SAMPLES * prod(field_shape[:-1])` elements, so its memory is bounded by one second of audio across all leading dimensions. The number of audio members therefore depends on the scene fields, not the episode duration.

The audio-block helper requires C-contiguous source fields and yields flattened views without copying the complete field. Non-contiguous fields fail before publication. This flat chunk contract preserves complete-field C-order bytes for both one- and multi-dimensional fields while allowing direct sequential member writes.

The writer keeps no history-sized temporary audio or nested-record spool. Fixed scene arrays are bounded by scene size and are serialized through an in-memory `arrays.npz` member. Stream records contain only tuples and scalars: encountering an array fails with an error directing the producer to fixed scene storage or telemetry. During writing, the only temporary file is the sibling output file used for atomic publication; it is removed on failure and renamed on success.

```mermaid
flowchart LR
  OBS["fixed scene and audio fields"] --> W["observation writer"]
  MIC[Ordered microphone settings and noise seed] --> W
  REC["ordered event/frame records"] --> W
  BLK["ordered audio blocks"] --> W
  W --> ZIP["v5 sidecar: fixed members + one member per nonempty audio field"]
  ZIP --> R["observation reader"]
  R --> WIN["bounded window: core + pre-roll + tail, at most 8s"]
```

## Reading Contract

The reader owns the archive and materializes only requested field slices. Stored audio supports byte-offset seeking, so a field read does not scan earlier blocks. Requests for each field must move forward and overlap the previous request's range; a restart or backward seek requires reopening the reader and replaying the required pre-roll. Event/frame JSONL remains forward-only and retains only the active overlap.

`core_s + pre_roll_s + tail_s` must be finite, nonnegative, and no greater than eight seconds. This applies at reader construction, before any field is materialized. A direct field read is limited to the same eight-second maximum. `save_observation_artifact` always requires explicit `stream_records` and `audio_blocks`; empty audio inputs remain valid for scenes without continuous-sample fields.

## Compatibility and Failure Modes

Archive format `sensetwin.replay_audio_observation` version 5 stores the complete acquisition settings for each declared microphone and the acquisition seed in fixed scene metadata. An offline scene without a separate acquisition seed uses the scene seed. Earlier archives lack this guarantee and require re-export from the original evidence.

The writer publishes atomically only after all records and audio blocks are complete. Arrays in stream records are rejected before publication. A malformed NPY header, a manifest/shape mismatch, a non-stored audio member, an out-of-bounds read, a backward read, or a gap beyond the previous overlap fails immediately rather than silently rescanning the archive.
