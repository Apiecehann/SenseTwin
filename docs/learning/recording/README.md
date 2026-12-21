# Recording

Recording owns the archive schema, writers, readers, and persistent episode data formats.

Source ownership is `sensetwin/learning/recording/`. It receives converted numeric and media values, so it can write and read an archive with no environment, simulator, or runtime attached.

Camera recording distinguishes the run's environments from the frame batch it receives. The live runner may supply only the environments selected by the recording's frame scope, and the recorder maps each batch position back to its original environment.

Audio replay sidecars use a streaming observation archive: fixed scene metadata and ordered event/frame records remain separate from one stored continuous-sample member per audio field. The writer streams audio blocks directly into those members, keeps fixed scene arrays in an in-memory NPZ member, and rejects arrays in stream records without history-sized temporary spools. A reader materializes only a bounded core window and its pre-roll and tail, with a maximum combined duration of eight seconds; older observation archive versions require re-export. Legacy contact-driver NPZ products retain their existing schemas and step alignment. Long-running producers may first stream complete scientific records through runtime-owned chunk storage, then materialize the compatibility NPZ at an explicit save boundary. RRD diagnostics remain per-step; neither bounded diagnostic retention nor optional streaming changes recording rows. Missing scientific chunks are errors, whereas diagnostic sink failures remain isolated from control and recording results.

## Contact evidence

Store complete [contact evidence](../../sensors/audio/README.md#contact-audio) aligned with the episode clock for [visualization](../visualization/README.md#contact-replay). Reject obsolete contact formats independently of observation archive validation.

```mermaid
flowchart LR
    A[Audio evidence] --> D[Episode storage] --> V[Replay]
    F[Causal Log-Mel] --> D
```

### Interval archive

The [audio point stream](../../sensors/audio/README.md#point-continuity) stores measured and invalid rows separately. An older point stream remains available for legacy playback. Its missing interval evidence requires recapture for interval replay.

The Stage 0 target requires a distinct evidence version for the [audio interval boundary](../../sensors/audio/README.md#approved-interval-boundary). Preserve the raw timeline, surface references, validity and lifecycle through storage. Do not synthesize absent measurements from legacy events, inferred zeros or predictions. If a recording cannot supply the required evidence, report interval replay as unavailable.

```mermaid
flowchart LR
    A[Raw interval evidence] --> D[Versioned archive]
    D --> V{Required evidence present?}
    V -->|Yes| R[Replay]
    V -->|No| U[Interval replay unavailable]
```

## Sensor storage

Image sensors have one storage path. Camera and tactile colour frames are declared as `frame` and written through the camera/frame schema; numeric values and metadata are declared as `scalar` and written through the sensed-schema path. `RunRecorder` refuses a frame declaration in its scalar sensor mapping so one image cannot be copied into both schemas.

Camera products are classified by role. `rgb` is the LDR sensor observation and `depth` remains the existing metric sensor sample. `rgb_hdr` is a diagnostic RRD product enabled per camera by `record_hdr`; it preserves float32, uses the same lens transform as the LDR frame and carries the normalized ISP summary in the camera schema. It is deliberately absent from `Episode`, `Row`, HDF5, Zarr and LeRobot.

Future semantic, instance, albedo, normal or motion-vector capture extends the diagnostic/label product set. Those names must not be added as `observation.images` entries or treated as real-sensor inputs without an explicit downstream contract.

Tactile images are sensor series in collected datasets because policy inputs consume that representation. The archive stores each tactile image once, in frame storage, without repeating it as scalar data.

## Incoming Connections

Runtime adapters provide validated channel declarations, converted per-step rows, sensor product maps, camera and tactile frames, diagnostics, and episode boundaries. The adapter owns live-state acquisition, ISP normalization and unit conversion; recording owns product-role validation, storage, indexing, and retrieval.

## Outgoing Connections

Recording returns archive paths, manifests, episode metadata, readers, and exported dataset inputs for visualization, training, replay, and evaluation. Consumers do not need a live simulator.

Read [schema.md](schema.md) for the archive layout: the per-episode group, the named sensor series with their `spec` attribute, and the three readers' one interface.

Read [replay_audio.md](replay_audio.md) for the replay observation sidecar's bounded sample storage and sequential event/frame contract.
