# Known upstream bugs

## Newton can report a zero normal near contact

Newton [#4477](https://github.com/newton-physics/newton/pull/4477) addresses small positive gaps misclassified as overlap. The earlier GJK distance query could return zero distance and a zero normal as soon as the simplex came within tolerance. The fix checks whether a supporting plane proves separation and improves closest-point calculations on triangles. When separation is established, the result preserves a positive gap and a directed unit normal.

Newton merged [34ea3128](https://github.com/newton-physics/newton/commit/34ea31288f6be2cb331c75fa2cb1b7b533230aa0) on 2026-10-06 and included it in [v1.7.0](https://github.com/newton-physics/newton/releases/tag/v1.7.0). The investigated checkout at `thrid-party/newton` used `feat/vbd-kernel-fusion` at `df4760d4` (`v1.6.1-34-gdf4760d4`). Its geometry code matched v1.6.1 and its history lacked the fix.

## Hang-mug evidence

The intermittent failure occurred in a headless PBR hang-mug run at SenseTwin `f9ae3155` with seed 0, a 0.099 kg white ceramic mug, a walnut rack and 0.05 mm rolling resistance length. A diagnostic run continued past the rejection to observe neighboring substeps.

```mermaid
flowchart TD
    A[Replay of gripper pad and convex mug wall] --> B[MPR did not confirm contact]
    B --> C[GJK simplex distance fell below tolerance]
    C --> D[Zero distance and zero normal]
    D -->|Matched recorded local contact points| E[Newton collision update 786]
    E --> F[MJWarp reused the geometry for substeps 3141 through 3144]
```

| Observation | Recorded evidence |
|---|---|
| Collision update | The normal for `right_pad2` and `wall_17` was already zero before solving. Newton row 30 of 54 mapped to MJWarp row 40 of 42. |
| Four solved substeps | The frame, separation and activation threshold were zero. No constraint addresses were assigned. Exported force and torque were zero. |
| Neighboring substeps | The pair had unit normals at 3140 and 3145, with reported gaps of about 102.49 µm and 87.33 µm. The 96-substep trace contained no other anomalous rows. |
| CUDA replay | The simplex distance reached about 98.43 µm against a 100 µm tolerance. Both local contact points matched the recorded values to printed precision. |

The simplex distance alone cannot establish the true surface gap. The original pose trace is no longer available and the case has not been replayed on a fixed build. A separate rack-post and mug-wall incident lacked sufficient pose evidence for attribution. Use [Invalid Newton contact normals](newton_contact_normals.md) to decide how to handle a solved row regardless of suspected cause.

## Evaluating a candidate build

Check the actual Newton checkout. An ancestry result of 0 confirms inclusion and 1 indicates no ancestry. Inspect the geometry implementation for backports with different commit hashes.

```powershell
git describe --tags --always
git merge-base --is-ancestor 34ea31288f6be2cb331c75fa2cb1b7b533230aa0 HEAD
$LASTEXITCODE
git tag --contains 34ea31288f6be2cb331c75fa2cb1b7b533230aa0
```

Evaluate a compatible build separately from the custom VBD branch. Check IsaacLab, Warp and MJWarp compatibility and review [#4411](https://github.com/newton-physics/newton/pull/4411) and [#4427](https://github.com/newton-physics/newton/pull/4427) before attempting a backport. The [upstream regression](https://github.com/newton-physics/newton/blob/34ea31288f6be2cb331c75fa2cb1b7b533230aa0/newton/tests/test_collision_gjk_near_contact.py) covers positive gaps of 50 µm and 95 µm, touching and penetration.

For a new reproduction, replay identical convex geometry and poses on both builds. Check normal direction for separated shapes, retention of genuine penetrating contacts and the resulting SenseTwin occupancy and acoustic summaries. If the failure persists, report the minimal shape pair, revisions and replay evidence upstream with a reference to #4477.
