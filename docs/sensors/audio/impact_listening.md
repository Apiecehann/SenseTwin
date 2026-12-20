# Impact listening

This opt-in audio diagnostic isolates normal impacts between the specimen and support in registered rigid scenes during controlled gravity releases.

```mermaid
flowchart LR
    Scene[Registered scene with release pose] --> GPU[Newton GPU steps]
    GPU --> Evidence[Pair load and body motion]
    Evidence --> Check[Validate trace and bound work]
    Check --> Modes[Empirical support vibration]
    Modes --> Listen[Listening gain and WAV]
    Evidence --> Archive[Replay evidence]
    Archive --> Check
```

A release replaces the grasp and transport phases. Only solved specimen–support loads excite sound. A vertical relative motion approximation bounds available impact energy. The empirical support response and playback gain serve listening comparisons and do not establish microphone calibration, robot success or full scene acoustic acceptance.

## Capture and replay

Run `python -m scripts.impact_capture Tap outputs/pbr_acoustic_preview/empirical/tap` or `python -m scripts.impact_capture Bounce outputs/pbr_acoustic_preview/empirical/bounce` with the CUDA Newton backend. Each trial starts in a fresh process. Tap concatenates three independent releases. Bounce uses one release. Each solver substep advances separately for pair force sampling.

Run `python -m scripts.impact_listening outputs/pbr_acoustic_preview/empirical/tap outputs/pbr_acoustic_preview/empirical/bounce` to replay the saved captures. The renderer rejects missing strikes, discontinuities and inconsistent vertical momentum. It excludes resting contacts and slow settling. Each pulse receives a small empirical fraction of the lesser of vertical energy loss and compressive work. The audio engine supplies plate frequencies and mode shapes. The mounted plate approximation assumes wood for the supported board and stone for the heavy slab. The mixed waveform also undergoes an energy check before per-clip listening gain. Use the accompanying metrics for absolute level comparisons.

## Tap force comparison

Run `python -m scripts.impact_tap_v2 outputs/pbr_acoustic_preview/empirical/tap` to write the sibling `tap_v2` WAV and metrics. The comparison reuses the original archive and strike selection. It preserves rebound timing and uses a single playback gain to match the original clip's ungated K-weighted level, subject to peak headroom.

```mermaid
flowchart LR
    Archive[Validated Tap releases] --> Load[Resolved pair load]
    Load --> Block[Opposing striker end faces]
    Load --> Flex[Forced wood plate response bounded by modal work]
    Archive --> Motion[Board vertical acceleration]
    Block --> Mix[Signed volume acceleration]
    Flex --> Mix
    Motion --> Mix
    Mix --> Limit[Joint impact energy ceiling]
    Limit --> Clip[Listening comparison]
```

The flexural path estimates net work from the generalized force and modal velocity. Its radiation ceiling applies the original empirical impact efficiency to that work alone. The measured rigid motion paths use the face radiation estimates directly before the shared ceiling.

The empirical overhead model treats the board top as a baffled radiator and the cylinder as two opposing faces separated by an acoustic transit delay. This approximates cancellation at long wavelengths and ignores shielding by the contact patch. The aluminum-like cylinder accelerates opposite the board load. Its estimated axial resonance exceeds the solver bandwidth. The model omits unresolved ringing. The wood plate uses the original modal approximation and mounting loss, with spatially averaged loading across the flat striker face. Net rigid board motion includes the fixture response. The model approximates flexure independently of that motion and does not resolve individual rail reactions. Each event uses measured motion up to the next strike or the end of its response window. Component energies describe isolated contributions before interference. The coherent sum shares a single energy ceiling across all paths. This comparison cannot establish alloy identity or calibrated loudness.

## Guided Tap comparison

Run `python -m scripts.impact_tap_v3 outputs/pbr_acoustic_preview/empirical/tap --capture` for one guided stroke in the same registered scene. Omit the flag to replay from the sibling `tap_v3` archive.

```mermaid
flowchart LR
    Guide[Bounded vertical handle force] --> Scene[Newton Tap]
    Scene --> Evidence[Motion and pair force]
    Guide --> Work[Momentum and work check]
    Evidence --> Work
    Work --> Plate[Original empirical wood response]
    Free[First complete archived free drop] --> Plate
    Plate --> WAV[Shared playback gain]
```

The handle approximates a guided metal striker with a timed downward push and spring-damped return. It acts through the center of mass and contributes mechanical work only. This diagnostic does not simulate fingers. The solver retains the registered scene's contact parameters. The striker and board densities motivate aluminum and wood as listening priors. The guided replay requires a single uninterrupted load and accounts for handle impulse and work over contact. Separation is estimated from the lowest striker point relative to the tilted board top plane. Effective restitution describes relative center velocity at load boundaries and includes guide and fixture effects.
