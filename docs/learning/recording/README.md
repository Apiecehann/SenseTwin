# Recording

Recording owns the archive schema, writers, readers, and persistent episode data formats.

Source ownership is `sensetwin/learning/recording/`. It receives converted numeric and media values, so it can write and read an archive with no environment, simulator, or runtime attached.

Camera recording distinguishes the run's environments from the frame batch it receives. The live runner may supply only the environments selected by the recording's frame scope, and the recorder maps each batch position back to its original environment.

Image sensors have one storage path. Camera and tactile colour frames are declared as `frame` and written through the camera/frame schema; numeric values and metadata are declared as `scalar` and written through the sensed-schema path. `RunRecorder` refuses a frame declaration in its scalar sensor mapping so one image cannot be copied into both schemas.

Camera products are classified by role. `rgb` is the LDR sensor observation and `depth` remains the existing metric sensor sample. `rgb_hdr` is a diagnostic RRD product enabled per camera by `record_hdr`; it preserves float32, uses the same lens transform as the LDR frame and carries the normalized ISP summary in the camera schema. It is deliberately absent from `Episode`, `Row`, HDF5, Zarr and LeRobot.

Future semantic, instance, albedo, normal or motion-vector capture extends the diagnostic/label product set. Those names must not be added as `observation.images` entries or treated as real-sensor inputs without an explicit downstream contract.

Tactile images are sensor series in collected datasets because policy inputs consume that representation. The archive stores each tactile image once, in frame storage, without repeating it as scalar data.

## Incoming Connections

Runtime adapters provide validated channel declarations, converted per-step rows, sensor product maps, camera and tactile frames, diagnostics, and episode boundaries. The adapter owns live-state acquisition, ISP normalization and unit conversion; recording owns product-role validation, storage, indexing, and retrieval.

## Outgoing Connections

Recording returns archive paths, manifests, episode metadata, readers, and exported dataset inputs for visualization, training, replay, and evaluation. Consumers do not need a live simulator.

Read [schema.md](schema.md) for the archive layout: the per-episode group, the named sensor series with their `spec` attribute, and the three readers' one interface.
