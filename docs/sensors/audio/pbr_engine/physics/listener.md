# Listener evaluation

One-sentence responsibility: evaluate resolved acoustic sources at one or more true world poses through the direct native listener export while preserving the legacy no-listener exports.

The direct listener export handles both static and moving microphones. Resolved surface gains are retargeted once for static microphones and passed as one complex gain per mode with stride `0`. Moving microphones pass per-sample gain tracks with stride equal to the sample count. In both cases `sdt_pbr_render_principled_impacts_quad_listener` consumes the compiled plans and directly returns listener pressure at the 48 kHz audio rate. The legacy no-listener impact exports are unchanged.

```mermaid
flowchart TD
    OBS["CausalSceneObservation<br/>specs · poses · frame"] --> CHECK["listener validation<br/>identity · time · world geometry"]
    CHECK --> MOTION{"any moving microphone?"}
    MOTION -->|"no"| STATIC["static retarget<br/>one complex gain per mode · stride 0"]
    MOTION -->|"yes"| MOVING["moving retarget<br/>per-sample gain tracks · stride n"]
    STATIC --> EXPORT["sdt_pbr_render_principled_impacts_quad_listener<br/>direct listener pressure"]
    MOVING --> EXPORT
    EXPORT --> FRAME["ordered microphone frame"]
    LEGACY["legacy no-listener exports<br/>unchanged"] --> LEGACY_OUT["legacy scalar pressure"]
    BANKS["resolved modal surfaces"] --> STATIC
    BANKS --> MOVING
    EVENTS["direct and compact sources"] --> STATIC
    EVENTS --> MOVING
    ANCHORS["phase-free source anchors"] --> MOVING
    ANCHORS --> STATIC
```

## Coordinate boundary

`build_listener_track` receives the observation's optional world-to-group frame. It transforms each world microphone position as a point and left-composes its orientation as `q_group = q_frame * q_world`; interpolation and subsonic validation then operate in group coordinates. Before channel dispatch, the render entry creates an observation view whose world event positions are group points. Compact-source and registered-anchor APIs remain group-space and are not transformed again. Group apertures and ports are already group-space. Omni direction leaves audio unchanged, but the orientation contract remains consistent. Absent or identity frames preserve the previous bitwise path.

## Static listener evaluation

Static evaluation retargets each resolved surface once to the microphone's fixed true pose and passes one complex gain per mode with stride `0`. The projection uses absolute propagation phase \(e^{-jkR}/R\), not the one-metre reference factor \(e^{-jk(R-1)}/R\). The native listener export produces one pressure channel from that fixed geometry. Radiation damping remains the far-field solid-angle quantity derived from the resolved surfaces. The legacy no-listener exports remain available unchanged for callers that do not activate a listener.

## Moving listener path

The same native listener export accepts per-sample complex gain tracks with stride equal to the sample count. For each audio sample, each resolved modal surface is retargeted to that sample's microphone pose with absolute propagation phase, producing a complex gain whose real and imaginary parts drive the existing velocity and acceleration/omega channels. Surface motion and microphone motion therefore enter through the same retarded geometry. No one-metre pressure waveform is formed or converted on this path.

A body source requests only the frequency-aligned diagonal of each aperture projection, because each body mode uses the gain at its own modal frequency. The diagonal evaluator sums each mode directly over bounded node blocks and retains only the resulting frequency-by-sample output, rather than materializing every frequency/coordinate cross term. Prepared surface nodes, weights and mode values are read-only and belong to that body source's lifetime. Boundary and coordinate wrappers compose their diagonals, while grouped apertures scatter them into their declared coordinates. Mixed-coordinate frame transforms and posed apertures retain the complete projection and take its diagonal in the first implementation. Assembly sources keep their complete coordinate projection because assembled modes coherently mix component coordinates.

Direct and compact sources are calculated directly from source strength and source-to-microphone geometry, using the instantaneous distance \(r\) for the \(1/r\) amplitude and \(r/c_0\) for propagation delay. The one-metre reference is a separate source-domain power-budget and regression quantity, not an intermediate listener signal.

Both resolved modal surfaces and compact sources solve \(R=\lVert x_s(t-R/c_0)-x_r(t-R/c_0)\rVert\) through the shared physics-owned retarded-time helper. Source and receiver tracks use endpoint-clamped linear interpolation: a negative emission time samples the initial pose, while compact source strength outside the recorded interval is zero. A positive distance root is therefore valid even when \(R>c_0t\). Ordinary motion keeps the fixed-point arithmetic; if it does not converge, a trajectory-speed bracket and bisection fallback must still satisfy the residual tolerance. Invalid or non-converging geometry raises `RetardedTimeError` instead of silently returning an approximation. Static evaluation retains its direct-distance path. The helper preserves each caller's existing zero-distance policy.

The spatial architecture carries listener audio alongside independent source-domain radiated-power and budget metadata. Activating microphones adds one no-listener reference render for the top-level source-domain budget; each channel reports its own listener energy and geometry-corrected credit. The one-metre path remains available to legacy callers and regression, but it does not produce a coefficient or waveform from which microphone audio is derived.

### Aperture-free source limitation

An `AssemblyRadiationSource` fallback without a resolved aperture supports static or otherwise constant receiver geometry through its \(1/r\) amplitude only. A nonzero fallback with a moving receiver rejects explicitly: its `gain_track` cannot supply the propagation delay required by per-sample listener evaluation.

## Statistical sources and anchors

Phase-free statistical sources retain the existing power-versus-coherence scheduler. Each such source must declare a physical anchor so its listener projection has a defined origin. Independent random-event processes add expected power; tracks sharing an event retain coherence. A missing anchor is an error, not permission to place a statistical source at an arbitrary receiver.

## Scope

The listener path models free-field propagation to omnidirectional microphones. It adds no room reverb, occlusion or absorption. It does not alter the online Log-Mel algorithm or give `RobotSourceSlot` a sounding path. The real desktop 562 Hz load-removal measurement remains pending by user decision. The native listener export is implemented; see the canonical [verification status](../regression.md#verification-status). Later reviewed physics corrections upgrade the baseline to `golden_v10` with v9 preserved.
