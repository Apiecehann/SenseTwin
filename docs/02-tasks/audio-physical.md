## 17. Physical interactions for audio research

The audio interaction family uses the shared Franka Panda scene, table, joint
action channels, seeded resets and `tools/run_task.py` recording path. The robot
acts through contact. Object poses are written only during reset. No sound model
is loaded. Materials and support conditions are separate from appearance.

### 17.1 Experiment catalogue

| ID | Name | Interaction |
|---|---|---|
| 01 | tap | Repeated striker impacts on a supported specimen |
| 02 | place | Lower an object, release it, and withdraw |
| 03 | collide | A moving body strikes another free body |
| 04 | push | Push a block to a goal and let it settle |
| 05 | slide | Drag a loaded specimen over a flat surface |
| 06 | scrape | Drag a held specimen over geometric ridges |
| 07 | wipe | Reciprocate a compliant pad over a surface |
| 08 | roll | Release a rolling sphere on a plane |
| 09 | roll_ramp | Release a sphere on a ramp with a surface transition |
| 10 | bounce | Drop a sphere and observe successive impacts |
| 11 | sheet_rub | Rub a deformable sheet against a probe |
| 12 | sheet_fold | Move a sheet edge across a stationary edge and unfold |
| 13 | sheet_crumple | Compress and release a sheet |
| 14 | sheet_drag | Pull a sheet edge across a table |
| 15 | soft_compress | Compress, hold, and release an elastic specimen |
| 16 | soft_stretch | Extend and release an elastic specimen |
| 17 | soft_twist | Twist and release an elastic specimen |
| 18 | pour | Tilt a source vessel above a receiver |
| 19 | fill | Feed liquid through a stationary outlet |
| 20 | stir | Move a submerged paddle through liquid |
| 21 | drawer | Pull and close a guided slider with end stops |
| 22 | hinge | Open and close a hinged panel |
| 23 | latch | Deflect and release an elastic latch against a stop |
| 24 | button | Depress, hold, and release a spring plunger |
| 25 | spin | Rotate a loaded contact patch |
| 26 | screw | Advance and reverse a helical mechanism |
| 27 | slosh | Translate a liquid-filled vessel and stop |
| 28 | shake | Shake a vessel containing free solid beads |
| 29 | granular_pour | Tilt a vessel containing free solid beads |
| 30 | peel | Pull a bonded strip from a surface |
| 31 | tear | Separate the edges of a breakable sheet |
| 32 | cut | Drive a blade through a breakable specimen |

### 17.2 Data and acceptance

All 32 entries have a scene config and controller binding. This is a coverage
target, not a declaration that all 32 have passed physical validation. Runnable
task IDs are listed in the task registry. Existing workbench families supply
push, button, drawer, screw and cut (§15); refined placement reuses cube/plate (§19).

The privileged state records the specimen pose (m, xyzw), velocity (m/s, rad/s),
receiver pose, jaw loads (N), lift/contact milestones and sliding distance (m).
Geometric support proximity gates a measured specimen/support normal force;
proximity alone cannot register an impact or accumulate sliding distance.
The force channel is the sum of absolute contact-normal projections in N for
the named pair, including scrape ridges. It is sampled at the control clock.
Sliding integrates relative planar displacement only while geometrically on
the surface and with solved load at either endpoint of that control interval.
It is a control-resolution milestone, not a substep contact-duration estimate.
The regular recorder stores those observations, robot actions, body poses and
camera frames. All catalogue tasks select the factory workbench, OVRTX and
a 1280 x 720 scene camera; tap, place, collide and push declare these in their Python task configurations,
and the other tasks use their `audio-*.yml` sheets. The action and physics clocks
remain the project's.
Its control-rate data must not be presented as a physics-rate
contact-point/impulse archive for audio training.

Acceptance is task-specific: lift or contact where applicable, the named physical
milestone, and withdrawal, release, recovery or settling. A command completing its
phase schedule does not pass an episode. The pose servo is position control; its penetration
offset is not a calibrated normal-load command. The camera comes from the
shared sensor configuration, and videos use the standard recording reader.

### 17.3 Fidelity boundaries

Rigid friction parameters are numerical contact parameters, not calibrated
material acoustics. Scrape uses explicit geometric ridges. The deformable and
liquid models have the coupling and fracture limitations in §§17.5 and 17.7.
The catalogue itself establishes neither audio realism nor material fidelity.

Existing physical families provide push, button, drawer, screw and cut.
Button, drawer, screw and cut reuse their original task IDs and acceptance predicates.
Refined pushing adds supported, loaded travel and measured withdrawal (§21)
to the original pushing family's goal and settling checks.
Cut retains the source task's explicit presegmented rigid approximation.

### 17.4 Rigid motion variants

The motion family adds free-body collision, rolling, ramp release, bouncing and
loaded rotation. Roll acceptance compares measured linear travel with sphere
rotation after hand withdrawal; the hand must also clear the sphere vertically
so the terminal view exposes the released sphere.
Ramp acceptance counts travel and rotation only after release on the inclined
surface, requires their rolling ratio, and checks hand withdrawal; free flight
and table bounces do not count as supported rolling on the ramp.
Bounce acceptance requires two measured upward velocity reversals after a
released drop. Rotation accumulates only with solved
surface load. Refined collision requires a measured impact after robot release,
receiver movement, withdrawal and both bodies settling (§20). Ball motion is
integrated by Newton; no release velocity is assigned.

### 17.5 Deformable integration contract

The soft family uses the shared dynamic robot with Newton's coupled MJWarp/VBD
solver. Cloth has membrane and bending elasticity; soft blocks use tetrahedral
elasticity. Particle positions and velocities must be recorded and restored in
the regular replay path. A rigid-only replay is insufficient for these tasks.
The first integration supports one environment and refuses larger batches.
It also refuses a solver model that already contains tactile gel particles.

Manipulation clips use compliant attachments: each substep applies the spring
force to the particle and its opposite wrench to the rigid clip. Bench clamps
are explicit stationary boundaries. Peeling breaks interface bonds, and tearing
breaks a predefined seam between two meshes; neither represents arbitrary
continuum fracture. Their thresholds are simulation parameters, not calibrated
material values. The coupled solver's contact reaction approximation is the
same documented route as the existing `coupled` tactile pads (§14.7 of hardware).
Implementation and physical validation are tracked separately in the catalogue.
The crumple variant compresses a corrugated elastic sheet. Its reference mesh is
curved before rest lengths and bending angles are built; the initial state must
not contain a hidden flat-to-curved strain. It does not model permanent plastic
creases. A successful trial records loaded compression followed by release.
Sheet rubbing fixes the two side edges under stationary clamp bars. The robot
rubs the free middle; a loose sheet translating with the probe is not rubbing.
Sheet dragging requires both mean particle speed and clip translation speed
below 5 mm/s after the displacement milestone. The moving-sheet and moving-clip
negative controls are in `tests/tasks/test_audio_soft.py`.
Twist recovery requires both untwisting and returning the held material edge
near its rest position; a straight but still lifted edge is not unloaded.
The latch uses a stiffer elastic material than the foam pad so gravity alone
does not depress it against its stop. Its modulus is a simulation setting,
not a calibrated plastic specification. `tests/deps/test_audio_latch.py` checks
gravity sag, force-driven bending and sustained recovery after unloading.
Latch deflection and recovery use the unloaded tip height measured before
contact, after gravitational settling. The reference freezes on first loading;
withdrawal cannot turn a still-depressed tip into a new resting reference.

### 17.6 Passive hinge

The hinged panel has one passive vertical revolute joint, angular damping and
mechanical limits. The robot grasps its handle, follows an arc, closes the panel
and releases. Only the robot receives action targets. Acceptance requires a
measured opening angle, closure, low angular speed and unloaded open fingers.

### 17.7 Vessel contents

Shake and granular pouring use independent rigid beads and an open compound
vessel. The fingers grasp the vessel; contents are never assigned velocities.
The granular receiver has its own contact response. A free bead drop onto its
USD floor in `tests/deps/test_audio_receiver.py` checks impact retention and
settled height without position clamping.
Liquid variants reuse Newton implicit MPM with the vessel's measured motion as
the collider boundary. This first liquid integration is one-way: the liquid
responds to the robot-held vessel, but its changing wrench does not feed back
to the rigid arm. It is suitable for task/trajectory development, not a claim
of calibrated coupled fluid manipulation. No synthesized sound is produced.
Filling pours through a fixed funnel into a receiver. Four inclined panels
drain toward a central outlet; rendering, rigid collision and MPM use the same
geometry definition. An off-centre liquid-column test checks gravity drainage
in `tests/deps/test_audio_liquid.py`. Stirring holds a paddle
in a stationary basin; sloshing translates a filled vessel and then stops.
Liquid transfer uses a side grasp 15 mm above the specimen origin, below its
40 mm rim. The hand approaches toward -Y at 45 degrees below horizontal; the
cup pours toward -Y with the receiver in front of the lip. The jaw closing
axis stays horizontal along X. Sloshing keeps its existing top grasp.
For filling, the source cup starts at Y = -0.27 m so the oblique wrist clears
the funnel during pickup; transport starts only after clearing its upper rim.
Liquid particle positions/velocities accompany rigid poses in each recording.
The inherited coarse MPM model can cluster particles and drift in occupied
volume (§16); particle retention is not a validated free-surface measurement.
Shake/slosh acceptance also requires four measured direction reversals with at
least 25 mm of travel from each turning point; pickup and transport alone do not
qualify. Stirring records ticks with a moving paddle and moving fluid adjacent
to its immersed faces; distant stationary fluid does not dilute that local
measurement. Online and offline checks use
the same predicates in `tasks/audio_contents/acceptance.py`.

### 17.8 Running and tracking coverage

`python tools/audio_suite.py --list` prints all 32 task selectors and controllers without
starting a simulator. `--task tap slide` runs the selected tasks sequentially;
`--task all` runs the full catalogue. The example in `examples/audio_suite/`
states every option. Each trial gets a fresh process and its normal recording.
`--camera` records images during collection. Existing trajectories also support
offline video rendering with `tools/replay_render.py` (docs/11-recording §14).
`--status` reads each task's latest local run without starting simulation; an
unfinished run and a completed failure are distinct from a completed pass.
The suite manifest records command errors separately from unsuccessful physical
episodes, and only a completed summary with a successful episode counts as a
pass. The existence of a config or a recording never counts as validation.
Refined sheets use the shared workpiece presentation (§22); framing is checked
against the complete interaction, including vessel contents and release arcs.
