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
