# A05 tuning

## Continuous instrument

Bind the [continuous soundbox](../../sensors/audio/pbr_engine/physics/soundbox.md) to the installed half-turn and translate from the instrument origin into world metres. The strings share the speaking segment's saddle point. Sum their incremental world forces there and return one world velocity to both. Use the asset outline, opening, panels and bridge dimensions. The saddle replaces the intersecting bridge material. The mounting stiffness, solid properties and damping remain unmeasured estimates. The empirical preview below is a separate reference.

The approved replacement uses a continuous dispersive string with distributed geometric nonlinearity and a moving blade footprint in material coordinates. The existing thirteen segments and 1.8 kHz body limit remain historical comparisons. Track local strain after release. Record the opening preload, equilibrium, mounting and surface estimates, physical pick footprint and timed shaft and blade motion with the [accepted trajectory](README.md#interval-ownership).

```mermaid
flowchart LR
    N[Prescribed nut take-up] <--> S[Continuous string]
    P[Blade contact patch] <--> S
    S <--> B[Bridge, top, sides and independent back]
    B <--> I[Interior air]
    I <-->|Sound hole| A[Exterior and room]
    B <--> A
    A --> M[Read-only microphones]
```

Resolve the back independently of the top support approximation. Exchange loads and motion at both string ends and pressure and normal velocity on moving surfaces. Verify [calibration](aud05_pitch.md#continuous-calibration) and [independent convergence](aud05_validation.md#continuous-reference) before adopting the new model.

Reconstruct the blade marker and worm angle from accepted rigid poses and velocities by cubic Hermite interpolation on each physical partition. Use the installed base frame, the post centreline radius and the [continuous nominal map](aud05_pitch.md#nominal-continuous-dispersion). The speaking string has no rigid collider. Its pick traction comes from the local acoustic contact law. Grip impulses belong to Newton.

Approximate the blade near its marker by the rounded edge of a 2 mm thick tip. Resolve the gap to the string centreline with the string radius included. Integrate an elastic foundation across a strip one string diameter wide. Its normal stiffness is the empirical blade stiffness per nominal contact area. Shear stiffness and friction remain estimates. Transport the local tangent axes with the contact normal and compare the projected motion work against the physical blade work. The passive comparison adds a second string with 3% greater linear density and fixed nut on the same saddle. Both use the [same air field and boundary solve](../../sensors/audio/pbr_engine/physics/soundbox.md#continuous-string-closure).

## Geometry and task binding

The [approved migration](README.md#a04-and-a05-graph-migration) keeps one installed A string. Derive the elastic body and air loading from the outline, top and back thicknesses, side walls, round opening and bridge geometry. Record estimates for missing material and connection properties. Recompute static equilibrium for the selected basis and shaft preload, including bridge displacement. A fixed four-component correction cannot follow a change in mode count.

```mermaid
flowchart LR
    Assets[Geometry and materials] --> Body[Bridge, plates, walls and air]
    Assets --> Parameters[One empirical A string]
    Parameters --> Map[Bidirectional tuning map]
    Map --> Control[Expert and scripted observations]
    Map --> Score[Script and policy scores]
    Parameters --> A[Active string]
    Pick[Observed blade motion] --> A
    Shaft[Settled and current encoder] --> Map
    Map -->|Prescribed take-up| A
    A <--> Body
    Test[Passive test string only] <-.-> Body
    Body --> Mic[Bench microphone]
```

Use the [same empirical law](aud05_pitch.md#shared-tuning-law) for control, observations, scoring and synthesis. Keep the blade trajectory in the string frame and the shaft boundary prescribed under default one-way coupling. Test a second string with distinct properties only in the [shared-bridge experiment](aud05_validation.md#replacement-gates). This model carries no claim of specimen calibration.

## Drive selection

Use the [current recording revisions](README.md#recording-and-independent-replay) for replay. Recapture after changing the graph, geometry or empirical model. Offline replay requires the original calibration provider and forbids model substitution.

Capture shaft angles and pick poses at physical step boundaries before acoustic interpolation. The [render session](../../sensors/audio/pbr_engine/render/README.md#assembly-session) owns the recording and replay contract. Online delivery follows simulation time with no wall-clock guarantee. Drive persistence defaults off and is independent of strict audio archiving and diagnostics. Disabling strict audio archiving still suppresses that archive. Offline results cannot replace observations already due to a controller.

Use `--drive-only` to capture A05 motion without online audio. With `--strict-audio`, add `--record-drive` to retain the motion alongside the online run. Select result products with `--strict-outputs` and omit the strict NPZ independently with `--no-save-strict-audio`. See the [seed 42 results](aud05_validation.md#seed-42-graph-results) for replay and outstanding acceptance checks.

The tuning task drives the passive A-string tuner and evaluates the expert from the shaft encoder and swept pick geometry.

```mermaid
flowchart LR
    Robot[Two arms] -->|Left palm weld| Pick[Mounted blade]
    Robot -->|Left jaw clearance| Grip[Pick handle]
    Robot -->|Both pads loaded| Clutch[Clutch and brake] --> Shaft[Worm shaft]
    Robot -->|Measured jaw axis and position| Expert
    Clutch -->|Park shaft and open jaws| Robot
    Shaft -->|Every physics step| Clutch
    Shaft --> Pitch[Nominal pitch]
    Pick -->|Control interval| Crossing[Soundhole crossing]
    Pitch --> Crossing --> Expert[Pluck and turn expert]
    Expert -->|Share remaining correction across turns| Robot
    Crossing --> Score[Released pitch, travel and framing]
    Pitch --> Score
```

The palm weld carries the pick throughout the episode. The left jaws leave room for the pads and transient motion around the solid handle. Only the tuner requires bilateral pad load.

The modeled soprano has four posts and one installed A string. The fixture starts the button angled to leave wrist travel in the required direction. The encoder references this opening pose for the sampled preload. The motion controller and scorer use the [shared tuning law](aud05_pitch.md#shared-tuning-law). A crossing identifies a stroke for the expert. Its tolerance cannot establish blade compression, contact work or radiated pressure. The task records no fixed-energy pluck.

Between four alternating pick strokes, the right hand makes three short turns. The controller corrects lateral tracking error along the jaw axis and anticipates wrist motion. The jaws open with the brake engaged and close again at the parked angle for the next turn. The flat button keeps the wrist aligned with the previous stop. Each turn requires current load on both pads. The expert divides the remaining correction across the remaining turns and parks the shaft at each stop. See [integrated validation](aud05_validation.md) for the contact and motion evidence.

The model spaces the upper pair of idle tuners and the lower row of posts 34 mm apart to clear the rotating fingers. The active post, string path and 14:1 worm ratio stay fixed. The A and E buttons share a slim profile to clear the rotating fingers. The active button fits its rectangular grip proxy. Contact depth measures overlap against that box, including the space at its rounded corners. The idle buttons use convex hulls of their own shells.

The string drive samples the mounted blade and shaft after each scene update. It projects the blade into a right-handed frame at the material node of the tapered A string, with the first axis running from nut to saddle. The configured tension change per radian and speaking length compliance determine the effective take-up relative to the settled shaft. The shaft is a prescribed boundary. The robot receives no reaction from the string solver.

## Instrument graph

The empirical provider `--strict-audio sensetwin.envs.sim2real_bench.empirical_a05:instrument` keeps one installed A string. Select `--strict-audio sensetwin.envs.sim2real_bench.empirical_a05:shared_bridge` to add B with the same opening preload and 3% higher linear density. B labels a passive element, with no prescribed musical pitch. Both use the same bridge trace. Neither provider supplies measured calibration.

A custom provider can add sympathetic strings through the same [element and junction declarations](../../sensors/audio/pbr_engine/physics/assembly_graph.md#connected-time-domain-elements). Their nuts remain fixed and the pick never drives them directly. The mechanical task and its scoring still track A. The single installed string in the robot scene alone provides no calibration for extra acoustic elements.

```mermaid
flowchart LR
    Tip[One blade] --> A[Active A string]
    Shaft[Tuner] --> A
    A <-->|Saddle| Body[Shared three-axis bridge and dry body]
    Fixed[Fixed nuts] --> Passive[Passive strings]
    Passive <-->|Saddles| Body
    Body <--> Air[Cavity and exterior]
```

The [seed 42 trials](../../sensors/audio/pbr_engine/render/string_trials.md#episode-reproduction) document the historical model. Check a new configuration with a pluck from rest at fixed tuning. A coupled passive string can acquire energy through the bridge with zero direct boundary work. Disconnect its bridge transfer as a control and verify it stays at rest. Repeat with different string counts and declaration orders to check that connections determine the response.

## Measured string audio

```mermaid
flowchart LR
    Setup[Calibration and settled boundary] --> Recorder
    Pose[Substep pose and shaft] -->|Immediate consumer| Knots[Linear interpolation per physics interval]
    Pose -->|Strict microphone only| Buffer[Eight device snapshots]
    Buffer -->|One frame readback| Knots
    Previous[Last committed endpoint] --> Knots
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

The strict microphone first consumes pressure at the 30 Hz observation deadline. After each brake update the drive copies the current blade pose and shaft angle on the simulation device. Each adjacent pair, starting with the settled or previous frame endpoint, drives 200 samples at 48 kHz. One recorder call covers all eight 240 Hz intervals. A failed solve retains the snapshots. A failed microphone publication retains the solved pressure and the previous microphone state for retry at the same deadline. Complete the retry before stepping again.

Strict replay requires the enclosing calibration reference and measured tension per shaft radian to match the [archived drive](../../sensors/audio/pbr_engine/render/strings.md#episode-evidence) exactly. Older captures without shaft evidence cannot establish this relationship. Keep an independent copy of the digest to detect replacement of the entire recording.

The provider supplies the actual installed strings at settled preload, measured tuner sensitivity, compliant pick, dry body and bridge response, cavity coupling, separated losses and exterior transfer for the installed receiver geometry. The picked string is the tuned A. Every other supplied string is passive and shares the body. The repository has no complete measured set for this instrument. Requesting string audio without those inputs fails. Nominal expert pitch, a geometric crossing or a rendered recording cannot substitute for calibration. The drive uses a single contact node and linear interpolation between measured blade positions. It cannot resolve an excursion missed by the physics clock.

## Empirical preview

Both [empirical configurations](#instrument-graph) use the [vented soundbox reduction](../../sensors/audio/pbr_engine/physics/assembly_graph.md#vented-soundbox-reduction). Use the asset's radial outline, round opening, plate and rib thicknesses, bridge and saddle dimensions and installed speaking segment. The installed shape is the loaded reference. The dry basis uses square cubic spline cells with 48 intervals across the longer extent of the outline and retains elastic modes through 1.8 kHz, plus the free air plug. Reconstruct its static offset and required wind from the actual installed string tensions for each compilation. Preserve the original blade frame and settle the vent at ambient pressure.

The following unmeasured estimates define this preview. Approximate mahogany as isotropic with effective bending modulus 6 GPa, Poisson ratio 0.3, density 560 kg/m³ and loss factor 0.035. Use effective densities of 850 and 1400 kg/m³ for the bridge and saddle. Model side wall compression including glue flexibility with 100 MPa effective modulus and support the back rim with 1 MN/m² distributed stiffness. The vent uses top thickness plus 1.7 radii for effective length and 35/s amplitude decay. A single equivalent disk of projected body area radiates net flow toward the Bench microphone. Uniform cavity pressure, the compact source and prescribed support omit internal standing waves, directivity and fixture vibration. Replace these estimates with measurements before interpreting absolute pressure.

```mermaid
flowchart LR
    Assets[Asset geometry and estimates] --> Basis[Dry soundbox and saddle]
    Episode[Settled string law] --> Balance[Static bridge and wind]
    Basis --> Balance
    Balance --> Graph[Physical instrument]
    Drive[Measured blade and shaft] --> Graph
    Graph <--> Air[Single vented cavity]
    Graph <--> Disk[Equivalent radiator]
    Disk --> Microphone[Bench receiver]
```

See the [empirical pitch check](aud05_pitch.md). The empirical label travels with the archived model. Replay verifies numerical consistency alone. A geometric crossing can still miss the modeled node and contribute no pick work.

### Spatial and bandwidth checks

Use `python -m tests.envs.soundbox_refinement` for the [same-model checks](aud05_validation.md#replacement-gates). The native dense solve uses 48 cells across the long axis. The independent sparse eigensolver in the test refines this grid at fixed 1.8 kHz bandwidth. Both use the same physical geometry, contact drive, plate quadrature and projected ports. The mass threshold divides diagonal inertia by one cell of the thinner plate. The production grid omits nearly unsupported functions below 1e-11 to limit the upper spectral range. The reference uses 1e-14 because discarding even tiny supports can add artificial bending stiffness at finer spacings. Repeat with `--mass-floor 1e-11` to measure sensitivity.

For the 22 s shared-bridge seed 42 fixture at 48 kHz with native library SHA-256 prefix `e70b1c36`, all four release samples match and all 220 blocks balance at each reported resolution. Phase and work columns give the largest absolute differences across the strokes.

| Grid or bandwidth change | Relative pressure L2 | Phase (rad) | Relative pick work |
| --- | ---: | ---: | ---: |
| 48 native to 48 sparse with tighter threshold | 7.60e-6 | 8.86e-6 | 7.47e-10 |
| 144 to 168 cells | 1.17e-5 | 1.57e-5 | 4.04e-7 |
| 168 to 192 cells | 4.83e-6 | 8.68e-6 | 1.50e-7 |
| 48 native to 192 sparse | 1.46e-4 | 2.23e-4 | 2.25e-6 |
| 1.8 to 2.3 kHz at 48 cells | 1.95e-2 | 1.37e-2 | 1.10e-4 |
| 2.3 to 2.8 kHz at 48 cells | 2.51e-2 | 2.18e-2 | 1.31e-4 |

The 48-to-192 comparison shifts the strongest post-release peak by at most 0.00041 cent. The last two seconds differ by at most 1.77e-10 Pa. Run `python -m tests.envs.soundbox_refinement --bandwidth` to vary the retained dry modes from 42 to 54 and 67 independently. These differences exceed the pressure, phase and work budgets. The 1.8 kHz limit defines the empirical preview's bandwidth. Broadband modal convergence remains unresolved.

### Shaft precision diagnostic

The joint solver accepts FP64 travel in metres. For a 0.05 rad turn, a diagnostic conversion to absolute FP32 micrometre positions relative to the opening rounds the last position. Separate the corresponding terminal effort times endpoint discrepancy from the error inside the interval. Compare the original mechanical work with work on the changed inputs and verify the total discrepancy explicitly. Also retain a fixed physical travel comparison across changes to the gearing.

### Partial-turn diagnostic

For the historical scripts in this paragraph and the next, use checkout `2814d28a`. Run `python -m tests.envs.revoice_a05 SOURCE OUTPUT` to render the original empirical diagnostic with the nylon substitute. The original blade samples and shaft angles drive a new solve from rest. Preserve the original motion score and overlap as provenance. Only the listening copy receives a constant gain.

Run `python -m tests.envs.flex_a05 SOURCE OUTPUT` on the nylon v2 diagnostic to compare empirical v3 blade flexure at the original listening gain. Both versions use identical tip and nut endpoints. Compare contact sound separately from free decay. The unmeasured progressive contact softens entry while normal damping dissipates motion during contact.

Run `python -m tests.envs.diagnostic_a05 OUTPUT` in the GPU benchmark environment to exercise the empirical provider on seed 42 with a limited wrist excursion. It uses the normal approach, bilateral grip and score. The separate diagnostic recording is unsuitable for training as a tuning success.

```mermaid
flowchart LR
    Probe[Limited wrist and grip settings] --> Scene[Headless A05]
    Scene --> Score[Original task score]
    Scene --> Drive[Empirical substep recorder]
    Drive --> Replay[Pressure and feature comparison]
    Replay --> Diagnostic[Separate diagnostic archive and listening copy]
```
