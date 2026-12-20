# A05 integrated validation

Run `python -m tests.envs.audit_a05 OUTPUT SEED` with the native GPU Bench dependencies and a fresh output directory. This headless diagnostic uses the normal controller, score and inter-arm gate. The empirical receiver provides a reproducible tuning comparison without certifying installed acoustics.

```mermaid
flowchart LR
    Scene[Settled Bench scene] --> Expert[Normal A05 episode]
    Expert --> Gate[Score and inter-arm audit]
    Expert -->|Physics steps| Trace[Link poses, joints, shaft and tip]
    Expert -->|Solver gaps and pad loads| Grip[Overlap and contact persistence]
    Expert --> Receiver[Strict empirical receiver]
    Receiver --> Replay[Exact pressure and feature replay]
    Receiver --> Copy[Single gain listening copy] --> Pitch[Decay pitch per stroke]
    Gate --> Report[Validation report]
    Grip --> Report
    Replay --> Report
    Pitch --> Report
```

The pose archive starts at the settled boundary and uses world positions in metres with XYZW quaternions. Interval evidence refers to the ending boundary. Pad persistence uses direct simultaneous monitor readings above 0.01 N on both pads at each physics step, independently of the control interval peaks. Evaluate the tuner during clutch engagement and the mounted pick throughout the episode. For each engagement report the signed shaft change, both-pad unloading time before the next engagement or episode end and peak reverse travel from the disengagement angle over that same interval. Report non-pad overlap separately for each tool. Solver overlap describes collision proxies and excludes unreported contact pairs. Inspect the deepest pair names to distinguish the tuner from surrounding geometry.

The WAV uses the v3 listening gain unless that would clip. The [pitch measurement](aud05_pitch.md) starts from each geometric node exit delayed by the receiver propagation time. The encoder score and receiver estimates answer separate questions. A failed episode can produce a separate diagnostic replay for investigation.
