# Invalid Newton contact normals

The [simulation accumulator](README.md#acoustic-pair-summary-acquisition) counts rejected contact observations across solved substeps since the last drain. The error `acoustic pair capture rejected … invalid contact normal(s)` describes only the first offending row. Several observations can come from one collision update. See [Known upstream bugs](known_upstream_bugs.md) for a recorded example and the limits of that diagnosis.

## When a row can be omitted

The [audio runtime](../sensors/audio/README.md#contact-audio) needs a direction to separate normal impulse from tangential motion. A valid contact still supplies geometry and occupancy at zero impulse. A zero frame can hide a load when converting it to world coordinates, so zero force alone cannot establish inactivity.

```mermaid
flowchart TD
    A[Each solved contact observation] --> B{Finite nonzero normal?}
    B -->|Yes| C[Accumulate contact evidence]
    B -->|No| D{Exactly zero normal?}
    D -->|No| E[Count rejection and retain first example]
    D -->|Yes| F{Complete proof on the same solved MJWarp row?}
    F -->|Missing, uncertain or inconsistent| E
    F -->|Yes| G[Omit row from occupancy and load]
    C --> H[Advance clock once per substep after processing all rows]
    E --> H
    G --> H
    H --> I{Any rejections at interval drain?}
    I -->|Yes| L{Fault isolation enabled?}
    L -->|No| J[Reject interval and stop capture]
    L -->|Yes| M[Keep rejected measurements separate from usable points]
    I -->|No| K[Continue audio validation]
```

All of the following must hold together for the current solved substep.

- Contact and constraint counts fit their capacities, and the observation identifies the same world and contact unambiguously.
- The entire MJWarp frame is exactly zero. The separation and activation threshold are finite, with separation at or above the threshold.
- The contact has no assigned constraint addresses and no contact constraint refers back to it.
- Every component of the exported force and torque is finite and exactly zero.

Evaluate each occurrence independently, without a frequency limit or a collision-input trace. Even if every row is omitted, the substep remains in the occupancy denominator. The strict path rejects other invalid normals. [Interval capture](README.md#interval-capture) identifies the affected substep and retains the original observation for diagnosis.

## Investigating a rejection

Preserve the first example, run configuration, Newton revision and scene assets. Resolve the shape pair against that run's model. Capture the matching solved contact, constraint associations and exported wrench before the latest snapshot is overwritten. Check raw constraint load independently of world-space force. Numeric row positions can differ across backend boundaries.

Keep the interrupted preview separate from a fresh retry. Earlier frames can survive an incomplete capture even when the driver and final reports are missing. A successful retry demonstrates recovery only.
