# A05 tuning

The tuning task drives the passive A-string tuner and evaluates the expert from the shaft encoder and swept pick geometry.

```mermaid
flowchart LR
    Robot[Two arms] --> Pick[Mounted blade]
    Robot --> Clutch[Clutch and brake] --> Shaft[Worm shaft]
    Shaft -->|Every physics step| Clutch
    Shaft --> Pitch[Nominal pitch]
    Pick -->|Control interval| Crossing[Soundhole crossing]
    Pitch --> Crossing --> Expert[Pluck and turn expert]
    Expert --> Robot
    Crossing --> Score[Released pitch, travel and framing]
    Pitch --> Score
```

The modeled soprano has four posts and one installed A string. The motion controller uses the existing nominal tension law for feedback and scoring. A crossing identifies a stroke for the expert. Its tolerance cannot establish blade compression, contact work or radiated pressure. The task records no fixed-energy pluck.

The string drive samples the mounted blade and shaft after each scene update. It projects the blade into a right-handed frame at the material node of the tapered A string, with the first axis running from nut to saddle. The measured tension change per radian and the speaking length compliance determine the effective take-up relative to the settled shaft. The shaft is a prescribed boundary. The robot receives no reaction from the string solver.

## Measured string audio

```mermaid
flowchart LR
    Setup[Calibration and settled boundary] --> Recorder
    Pose[Substep pose and shaft] --> Knots[Sample-aligned linear interpolation]
    Knots --> Recorder[Coupled string recorder]
    Recorder -->|Completed intervals| Pressure[Receiver pressure and work]
    Recorder -->|At episode end| Evidence[Raw endpoints, model and digest]
    Shaft[Settled and substep shaft readings] --> Evidence
    Setup --> Evidence
    Evidence --> Check[Compare calibration and reconstruct take-up]
    Header[Strict recording calibration] --> Check
    Check --> Replay[Restore and render from rest]
```

Use the task copy returned by `aud05_strings.configure_strings` with the normal scripted collector. Supply a calibration provider for each settled episode, a live block consumer and an archive consumer. Direct integrations can call `bind_strings` once after settling and before stepping. The prior brake callback runs at its original physics time. Consumers receive only completed [string blocks](../../sensors/audio/pbr_engine/render/strings.md) before the next physics step. A failed solve or consumer aborts the run. At assessment the archive consumer receives the episode context, payload, digest and expected sample count. A run that diverges before assessment has no completed archive.

Strict replay requires the enclosing calibration reference and measured tension per shaft radian to match the [archived drive](../../sensors/audio/pbr_engine/render/strings.md#episode-evidence) exactly. Older captures without shaft evidence cannot establish this relationship. Keep an independent copy of the digest to detect replacement of the entire recording.

The provider supplies the actual installed strings at settled preload, measured tuner sensitivity, compliant pick, dry body and bridge response, cavity coupling, separated losses and exterior transfer for the installed receiver geometry. The picked string is the tuned A. Every other supplied string is passive and shares the body. The repository has no complete measured set for this instrument. Requesting string audio without those inputs fails. Nominal expert pitch, a geometric crossing or a rendered recording cannot substitute for calibration. The drive uses a single contact node and linear interpolation between measured blade positions. It cannot resolve an excursion missed by the physics clock.

## Empirical preview

Select `--strict-audio sensetwin.envs.sim2real_bench.empirical_a05:instrument` for an uncalibrated preview. The nylon substitute preserves the episode's nominal pitch curve by scaling tension and shaft sensitivity with linear density. The scorer still uses the installed string law. The compliant blade drives a dissipative string and a damped wooden top. Soundhole air inertia and the top share cavity pressure. A single equivalent disk radiates their combined volume flow toward the Bench microphone. This approximation omits room reflections and off-axis directivity. Replace the provider with installed measurements before interpreting absolute pressure or pitch accuracy.

```mermaid
flowchart LR
    Episode[Nominal string and settled shaft] --> Estimate[Empirical instrument]
    Geometry[Body and listener geometry] --> Estimate
    Estimate --> Drive[Existing substep string drive]
    Drive <--> Flex[Progressive blade flexure with normal damping]
    Drive <--> Top[Damped top modes]
    Top <--> Air[Cavity] <--> Hole[Soundhole air]
    Top --> Disk[Equivalent radiator]
    Hole --> Disk
    Drive --> Archive[Evidence marked empirical]
```

The empirical label travels with the archived model. Replay verifies numerical consistency alone. A geometric crossing can still miss the modeled node and contribute no pick work.

### Partial-turn diagnostic

Run `python -m tests.envs.revoice_a05 SOURCE OUTPUT` to render the original empirical diagnostic with the nylon substitute. The original blade samples and shaft angles drive a new solve from rest. Preserve the original motion score and overlap as provenance. Only the listening copy receives a constant gain.

Run `python -m tests.envs.flex_a05 SOURCE OUTPUT` on the nylon v2 diagnostic to compare empirical v3 blade flexure at the original listening gain. Both versions use identical tip and nut endpoints. Compare contact sound separately from free decay. The unmeasured progressive contact softens entry while normal damping dissipates motion during contact.

Run `python -m tests.envs.diagnostic_a05 OUTPUT` in the GPU benchmark environment to exercise the empirical provider on seed 42 without claiming a successful tuning episode. The isolated diagnostic narrows the approach to clear the neighboring button, assigns empirical grip contact properties and limits wrist travel to avoid driving the hand into the instrument. A turn requires contact on both pads. The normal scoring rule still evaluates the motion. The separate diagnostic recording is unsuitable for training as a tuning success.

```mermaid
flowchart LR
    Probe[Limited wrist and grip settings] --> Scene[Headless A05]
    Scene --> Score[Original task score]
    Scene --> Drive[Empirical substep recorder]
    Drive --> Replay[Pressure and feature comparison]
    Replay --> Diagnostic[Separate diagnostic archive and listening copy]
```
