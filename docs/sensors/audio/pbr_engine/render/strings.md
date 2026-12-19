# String sessions

`string_session.py` advances the [string and bridge model](../physics/assembly_graph.md#time-domain-string-and-bridge-model) and observes its [exterior load](../physics/radiation.md#coupled-exterior-load) through the fixed receiver filters in `exterior_field.py`.

```mermaid
flowchart LR
  Live[Live positions] --> Trial[Private block trial]
  Record[Recorded positions] --> Trial
  Checkpoint[Detached checkpoint] --> Trial
  Trial --> Bridge[Bridge and pick]
  Bridge <--> Cavity[Optional cavity loads]
  Bridge <--> Load[Exterior reaction]
  Data[Fixed exterior calibration] --> Load
  Data --> Field[Delayed receiver filters]
  Bridge -->|Same outward speeds| Field
  Field --> Publish[Commit complete block]
  Bridge -->|Interval work and storage| Publish
  Publish --> Checkpoint
  Publish --> Output[Sample indexed listener pressure and diagnostics]
```

Supply absolute nut and unloaded pick positions at the end of each consecutive 48 kHz interval, including sustained motion after release. The starting sample counts completed intervals. Replay branches from a detached in-memory checkpoint and follows the same operations as live blocks. The checkpoint preserves mechanical coordinates, acoustic states, cumulative radiation, pending arrivals and the clock. A rejected block leaves the previous state intact. Continue with held positions for the desired decay and flight tail.

Use a dry body and traceable separated losses. Match outward velocity rows, impedance and pressure columns in physical port order. Supply the shortest air path for each receiver and port in the same fixed geometry. The transfer already includes propagation phase. A real finite impulse response with zero static gain starts at the first whole sample on or after flight. Fit the remaining phase and amplitude against the supplied samples. Reject excessive complex residual at any calibration frequency. Accuracy is assessed only on that grid. Validate the bandwidth and sampling against the intended motion and geometry. Broadband transients outside the fit band remain uncalibrated.

Each pressure column is one receiver in pascals. The field is a readout of energy already debited at the load. Applying another direct flight path or charging a second radiation loss would double count the exterior. The session operates on supplied SI trajectories independently of task extraction and archive persistence.
