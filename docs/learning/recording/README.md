# Recording

Recording owns the archive schema, writers, readers, and persistent episode data formats.

Source ownership is `sensetwin/learning/recording/`. It receives converted numeric and media values and must not import live environments or simulation backends.

Camera recording distinguishes the run's environments from the frame batch it receives. The live runner may supply only the environments selected by the recording's frame scope, and the recorder maps each batch position back to its original environment.

Image sensors have one storage path. Camera and tactile colour frames are declared as `frame` and written through the camera/frame schema; numeric values and metadata are declared as `scalar` and written through the sensed-schema path. `RunRecorder` refuses a frame declaration in its scalar sensor mapping so one image cannot be copied into both schemas.

Tactile images remain available as sensor series in collected datasets because policy inputs consume that representation. The duplicate buffer removed here is the recorded archive's second scalar copy of the same image.

## Incoming Connections

Runtime adapters provide validated channel declarations, converted per-step rows, camera and tactile frames, diagnostics, and episode boundaries. The adapter owns live-state acquisition and unit conversion; recording owns schema validation, storage, indexing, and retrieval.

## Outgoing Connections

Recording returns archive paths, manifests, episode metadata, readers, and exported dataset inputs for visualization, training, replay, and evaluation. Consumers do not need a live simulator.
