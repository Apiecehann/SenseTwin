# A05 integrated validation

## Replacement gates

Keep the production baseline until the candidate passes the [paired trials](../../sensors/audio/pbr_engine/render/string_trials.md#replacement-experiment) and the first-entry policy is explicitly chosen. Missing provenance, failed recovery or excess cost blocks replacement.

| Measurement | Required result |
| --- | --- |
| 22 seconds at 48 kHz | All 220 independent 4,800-sample balances pass unchanged tolerances |
| Pressure against the same 768 kHz full solve | Relative L2 error at most 0.1% |
| Four releases | Identical sample indices and maximum phase difference at most 0.001 rad |
| Per-pluck input work | Relative error at most 0.001% |
| Native and end-to-end elapsed times with diagnostics off | Each median at most 105% of its paired baseline |

Both policies passed the recorded seed 42 numerical and time thresholds. The [paired evidence](../../sensors/audio/pbr_engine/render/string_trials.md#paired-results) shows mixed first-contact errors. Keep the ordinary session as default pending explicit selection and verification of the release build.

Report absolute tail error, passive-string storage and first-contact impulses separately. Compare online and offline pressure, final state, sample decisions and fallback locations on the same backend with fixed 4,800, alternating 200 and 1,600, irregular and single-sample contact blocks. Restore random checkpoints and checkpoints at contact boundaries. Also test independent recording and result switches, record-only without a library and online operation without drive files.

Run `python -m tests.envs.audit_a05 OUTPUT SEED` with the native GPU Bench dependencies and a fresh output directory. This headless diagnostic uses the normal controller, score and inter-arm gate. The empirical receiver provides a reproducible tuning comparison without certifying installed acoustics.

```mermaid
flowchart LR
    Scene[Settled Bench scene] --> Expert[Normal A05 episode]
    Expert --> Gate[Score and inter-arm audit]
    Expert -->|Physics steps| Trace[Link poses, joints, shaft and tip]
    Expert -->|Solver gaps and pad loads| Grip[Overlap and contact persistence]
    Expert --> Receiver[Strict empirical receiver]
    Receiver -->|One rendered block per control frame| Balance[Work and energy balance]
    Balance --> Report
    Receiver --> Replay[In-memory pressure, ADC and feature checks]
    Receiver --> Copy[Single gain listening copy] --> Pitch[Decay pitch per stroke]
    Gate --> Report[Validation report]
    Grip --> Report
    Replay --> Report
    Pitch --> Report
```

The pose archive starts at the settled boundary and uses world positions in metres with XYZW quaternions. Interval evidence refers to the ending boundary. Pad persistence uses direct simultaneous monitor readings above 0.01 N on both pads at each physics step, independently of the control interval peaks. Evaluate the tuner during clutch engagement and the mounted pick throughout the episode. For each engagement report the signed shaft change, both-pad unloading time before the next engagement or episode end and peak reverse travel from the disengagement angle over that same interval. Report non-pad overlap separately for each tool. Solver overlap describes collision proxies and excludes unreported contact pairs. Inspect the deepest pair names to distinguish the tuner from surrounding geometry.

Each control frame covers eight physics steps. The audit records clutch and parking state before braking and measures poses, pad loads and solver gaps after braking at every step. It checks shaft and tip boundaries against the archived trajectory. Energy rows cover complete control frames. The [string balance](../../sensors/audio/pbr_engine/render/strings.md#work-during-tuning) includes the actual opening storage and prior radiation at each frame. Report discrepancies separately from pitch and audibility. Shaft work measures the modeled nut drive, without estimating motor efficiency or equating it to rigid contact work.

Check continuity between consecutive frames and the [balance tolerance](../../sensors/audio/pbr_engine/physics/robot.md) of each frame. The separate cumulative check requires less than 10⁻¹⁰ J absolute residual at every frame boundary, nonnegative heat and nondecreasing cumulative radiation.

Listening and pitch analysis use the original receiver pressure before digitization. The WAV uses the v3 listening gain unless that would clip. The [pitch measurement](aud05_pitch.md) starts from each geometric node exit delayed by the receiver propagation time. The encoder score and receiver estimates answer separate questions. A failed episode can produce a separate diagnostic replay for investigation.

## Wider interval diagnostic

For a wider interval, pass `tests.envs.wide_a05.wide_task()` to the same audit in place of the default task and use seed 34. The diagnostic starts 28 cents sharp, beyond the normal sampling range. The seed still determines the target and arm noise. Use this case to compare four plucks across three corrections. Check both tuner pad loads during each correction and inspect the release intervals and nearby tuner clearance before accepting a run.

```mermaid
flowchart LR
    Sample[Seeded target and arm noise] --> Case[Wider starting error]
    Case --> Motion[Normal grip and encoder feedback]
    Motion --> Score[Standard A05 assessment]
    Motion --> Evidence[Contact and travel trace]
```
