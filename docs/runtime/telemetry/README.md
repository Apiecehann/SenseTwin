# Runtime Telemetry

Telemetry owns structured diagnostic records, bounded live history, scalar aggregation, and complete chunked scientific artifacts. It is separate from standard-library `logging`, which remains the caller's human-readable output channel.

## Automatic-contact audio connection

The streaming audio producer sends ordered event, friction, motion, cache and diagnostic records to an injected chunk-spool collaborator. Runtime composition supplies the concrete spool, record factory and framed-record reader; the audio producer owns only their duck-typed contracts and the pure canonical provenance helpers. The spool is the detailed-history authority: consumers scan its verified, sequential chunks and retain counters or fixed-size metrics, while the runtime and benchmark do not keep episode-length event or friction arrays. A manifest is complete only after the writer closes successfully; missing, altered, truncated or out-of-order chunks fail consumption rather than yielding a trusted partial artifact.

Preserve measured zero work in ordered diagnostics. Report incomplete scientific evidence as a capture failure. Diagnostics cannot replace a missing scientific chunk.

```mermaid
flowchart LR
    AUDIO["audio streaming producer"] -->|"ordered records"| SPOOL["ChunkSpool<br/>bounded write buffer"]
    SPOOL --> CHUNKS["hash-verified JSONL chunks"]
    SPOOL --> MANIFEST["complete manifest"]
    CHUNKS --> APPLY["apply audit<br/>scalar counters"]
    CHUNKS --> BENCH["benchmark audit<br/>energy · motion · cache limits"]
    MANIFEST --> APPLY
    MANIFEST --> BENCH
```

The receiving record semantics and failure behavior are owned here; the [audio producer contract](../../sensors/audio/README.md#connections) declares its outgoing payload, and the [runtime lifecycle](../README.md#same-run-pbr-audio-collection) owns injection and finalization order. Diagnostic failures remain isolated from control, whereas incomplete scientific output fails finalization.

## Boundaries

```mermaid
flowchart LR
  SENSOR["sensors and env collaborators"] -->|"injected duck-typed protocol"| API["event / scalar / lifecycle"]
  API --> CORE["RuntimeTelemetry"]
  CORE --> RING["bounded record ring"]
  CORE --> AGG["bounded O(1) scalar aggregates"]
  CORE --> SUMMARY["low-frequency summaries"]
  CORE --> WRITER["bounded queue + single writer"]
  WRITER --> SINK["runtime-owned diagnostic sink"]
  PRODUCER["scientific artifact producer"] --> SPOOL["sequential chunk spool"]
  SPOOL --> MANIFEST["streamed manifest + validation"]
  CALLER["runtime composition"] --> LOG["stdlib logging"]
  SINK -. "failure counters only" .-> CORE
```

Sensors receive a protocol-compatible collaborator and never import `sensetwin.runtime`. The neutral protocol and record definitions have no dependency on runtime composition, concrete sinks, simulators, or scientific artifact storage. Runtime owns the concrete implementation, sink, writer, and lifecycle.

## Diagnostic Contract

- Lifecycle events, fixed-cardinality scalar aggregates, and periodic summaries are the default. Exact event/scalar retention requires explicit trace opt-in.
- Scalar aggregation is O(1) per observation and bounded by series count. Extra series are counted as aggregation overflow rather than retained without limit.
- The live ring has fixed record capacity. It reports first and last sequence numbers and cumulative dropped records; sequence numbers continue across ring overflow.
- The writer has a fixed queue capacity and one thread. It preserves submission order without serializing or synchronizing on the control path.
- `flush`, `export`, and `close` are explicit. Repeated calls do not append duplicate output. Callers invoke `close` from `finally` so diagnostic resources are released on exceptional paths.
- Diagnostic sink, queue, and export failures are counted and reported in snapshots. They do not replace a control result or escape a telemetry call.

## Scientific Artifact Contract

Scientific content is complete or the artifact is rejected. A sequential JSONL chunk spool writes records immediately and rolls files at a fixed record count. Its streamed manifest records chunk hashes, sizes, counts, and sequence bounds. Validation rereads the manifest and chunks with bounded memory and raises `ArtifactIncompleteError` when a chunk is absent, altered, or inconsistent.

The spool is independent of the lossy diagnostic ring and queue. Its `close` is idempotent and strict: an incomplete artifact raises, while a second close repeats the stored outcome. Callers place artifact finalization in `finally` when completeness must survive exceptions.

## Compatibility

Existing NPZ sidecars, RRD diagnostics, `timing.json`, and public recording APIs remain outside this package. RRD keeps its existing per-step alignment contract. Later migrations inject this core at producer boundaries; this change does not rewrite recording schemas or enable live sampling.

See [the runtime contract](../README.md) for orchestration ownership.
