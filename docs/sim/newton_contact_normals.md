# Invalid Newton contact normals

Use this guide when a capture stops with `acoustic pair capture rejected … invalid contact normal(s)`. The error reports an incomplete contact interval. It does not by itself identify a collision algorithm, a persistent failure or the number of distinct collisions.

## What the count means

The [simulation accumulator](README.md#acoustic-pair-summary-acquisition) counts invalid contact rows across the solver substeps since the last drain. It checks the direction before interpreting the load. A zero vector has no direction, and a nonfinite vector is also invalid. Only the first offending row is described in the error.

One contact can contribute several observations. In the recorded hang-mug case, Newton reused a single collision result for four solver substeps. Four observations therefore represented one collision update. Other configurations and other failures can produce the same count.

```mermaid
flowchart TD
    A[Newton collision update] --> B[Contact geometry reused by solver substeps]
    B --> C[Simulation observes each solved contact]
    C --> D{Finite nonzero normal?}
    D -->|Yes| E[Accumulate contact evidence]
    D -->|No| F[Count invalid observation and preserve first example]
    E --> G[Control boundary drain]
    F --> G
    G --> H{Any invalid observations?}
    H -->|Yes| I[Audio rejects the interval and capture stops]
    H -->|No| J[Continue normal audio validation]
```

The [audio runtime](../sensors/audio/README.md#contact-audio) needs a contact direction to separate normal impulse from tangential motion. Geometry and occupancy also matter when the impulse is zero. Dropping a row, borrowing a previous normal or substituting an arbitrary axis can change the resulting evidence. Keep the rejection in place.

## Known near-contact case

In a headless hang-mug capture using Newton `df4760d4`, a gripper pad approached a convex mug-wall segment. Replaying the captured poses showed that MPR did not confirm contact. The fallback GJK distance query reached a simplex distance of 98.43 µm, below its 100 µm tolerance, and returned zero distance and a zero normal. This intermediate distance alone does not establish the true surface gap.

The zero was present in Newton's collision output before constraint solving. The corresponding MuJoCo Warp contact frame was zero. The same pair had unit normals immediately before and after the four affected substeps. No constraint was assigned to that row and it carried no load. A separate rack–mug incident lacked the substep trace needed to draw the same conclusion.

Newton [PR #4477](https://github.com/newton-physics/newton/pull/4477) addresses false overlap reports for small positive gaps. Its presence in a build does not rule out other sources of invalid normals. A matching error message alone is insufficient to attribute a recurrence to this case.

## When it recurs

1. Preserve the error and run configuration, including the actual Newton revision, scene assets, collision settings and substep count. Resolve the shape pair against that run's model. Numeric shape identifiers can change between scenes.
2. Capture the offending collision update and its neighbors before the latest snapshot is overwritten. Retain body poses, geometry and margins for replay. Compare the collision input, mapped solver contact and simulation snapshot at the same substep. Row numbers can change at the solver boundary.
3. Check constraint assignment and raw constraint load independently of the world-space force. A zero contact frame can hide a nonzero load during conversion. If the row is loaded, persists across collision updates or first becomes invalid downstream, investigate that path separately.
4. Treat the interrupted preview as incomplete. Earlier frames can remain on disk even though the driver and final reports were never completed. Preserve the failed attempt and retry in a fresh output directory. A successful retry demonstrates recovery only.
