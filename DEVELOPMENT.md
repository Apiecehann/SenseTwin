# Development notes

## Generated impact and pouring audio - 2026-10-05

The requested sound-generation experiments now live in the platform's hardware,
task and tool modules. Optional ObjectFolder and FluidSound sources have fixed
revisions and file hashes in `deps/pins.py`; upstream sources are unchanged.
The shared modal stream preserves ringing, sample timing and per-environment
reset. Rigid drops generate blocks synchronously inside Newton's step observer.
Online pouring exposes cup actions, MPM state and causal audio through
`tasks.pour_audio.env.PourAudioEnv`. It is a direct Newton experiment, not an
IsaacLab robot task or a trained policy.

`tools/audio_validate.py --scenario rigid` passed 13 checks on both CPU and CUDA.
On the RTX 4090, 1,024 instances of the same 78-mode object each producing a 20 ms
block took 0.27 ms through the dense batch API, plus 2.23 ms for the separately
measured gain network. The CPU equivalents with two threads were 2.80 ms and
16.24 ms. The sparse per-environment event API cost 162.60 ms on CUDA, motivating
the dense API; these timings exclude physics, propagation, file I/O and policy.

`tools/pour_audio.py` and `tests/integration/test_generated_pouring.py` checked
three seeded 3 s controls: upright transferred 0 mL and stayed silent; pouring
transferred 88 mL; tilt-back transferred 26.875 mL. Values are particle mass
divided by density. Audio followed measured arrivals and decayed after excitation
ended. The flowing run took 10.86 s, including 0.10 s for online synthesis.
Container walls use a continuous hollow mesh to prevent corner leakage observed
with overlapping box walls. MPM forward collider motion starts from the current
pose and publishes the requested end pose after stepping/projection.

The online model uses approximate entrainment and radii, with uncalibrated
amplitude. Particle clustering is visible at the coarse resolution; reconstructed
water volume and surface height have not been validated. The fixed-radius bank
does not implement FluidSound's bubble coupling or establish real-pour fidelity.
`tools/audio_validate.py --scenario liquid --bubble-file ...` also accepts the
online experiment's approximate bubble export. Both official schemes produced
finite, nonzero audio from it. Built-in bubble controls passed all nine checks;
the official 5.485 s GlassPour trajectory took 5.17 s uncoupled and 76.59 s coupled.

The full serial regression passed 2,889 tests with nine existing skips in
2,892.93 s. Subsequent stream/step changes passed 276 focused tests; the final
custom-trajectory CLI and documentation checks passed 295 tests. Dependency
checking exited successfully with the existing upstream metadata warning.

## Linux review — 2026-09-30

This review uses the `Apiecehann` working tree, the fixed source revisions in
`deps/source_pins.py`, Python 3.12 and uv on Ubuntu 22.04 with an RTX 4090.
Results below distinguish implementation fixes, dependency exceptions and task
performance. README describes the user-facing commands.

### Replay rendering

Writing a recorded joint pose and running forward kinematics changes Newton
state without advancing the physics step counter. OVRTX caches transform updates
by that counter, so its scene could remain at the initial pose during replay.
The ordinary collection loop's pre-action observation is not the cause.

`tools/replay_render_scene.py` invalidates transform cadence before reading each
replayed row. This ports the focused fix from upstream
[commit c89bd1b](https://github.com/Apiecehann/Observation-Scaling-Law/commit/c89bd1be1c90e889f668bada1adfc3819b592800)
on `newton-1.5.1`. The regression checks ordering across multiple rows and views;
the optional RTX integration test compares a moving pose sequence with a
deliberately disabled invalidation control. On the isolated Linux RTX environment,
the real test passed: at a valid 0.8-radian joint offset, disabling the fix gave no
image change, while the first corrected frame changed about 2.18% of pixels.
Physics did not advance. Repeated fixed-pose reads show temporal image variation,
so the test checks motion against its measured repeat noise rather than claiming
byte-identical RTX output. The primary regression environment remains headless/Warp.

### Environment installation

A fresh install exposed two distributions owning the same native `pxr` files:
`usd-core` and `usd-exchange`. Installation order selected incompatible USD
libraries despite apparently satisfied metadata. The pinned IsaacLab setup
declares both on x86, so simply reinstalling packages cannot resolve that conflict.

The uv installer now keeps simulation on USD 25.11 and automatically creates
`.venv/model-converters` for Exchange and the URDF/MJCF converters. Files and JSON
cross this boundary; native USD objects and renderer plugin search paths do not.
Existing mixed installations use the same installer to remove the conflicting
providers and repair simulation USD. See
[the compatibility contract](docs/01-dependencies/converters.md).

`deps/excludes.txt` explicitly excludes Exchange from simulation installation.
This is a project compatibility exception: upstream metadata is still not fully
satisfied. The checker reports that absence and the existing Warp 1.13.0 versus
1.17.0 override as warnings; strict verification rejects them. The missing
transitive-dependency check was also corrected so it cannot hide absent packages.
A subsequent real scene build exposed another fresh-install gap: Newton
requires `newton-usd-schemas` for its USD importer, but its `sim` extra does not
install it. The schema package is now an explicit root dependency with an import
probe; the scene recovery test checks actual USD import and stepping.

### Test isolation and failed construction

A rejected `run_task` invocation left its state-only capabilities published on
`TaskEnv`, so later camera tests failed before constructing their scenes.
`capability_scope` now restores the prior publication on every exit. Tests cover
cold imports, exceptions and nested scopes.

A failed constructor could also leave a stage and physics callbacks alive,
causing subsequent scenes to report an existing table. `scene_construction`
cleans resources acquired by the failed build, preserves the original exception
and refuses to take ownership of an existing simulation. Regression tests cover
real pad callbacks and constructing/stepping a new GPU scene after failure.

Repository text checks now prune temporary environments and vendored/output
directories before walking them. Previously, they could read files being
replaced by an independent installation and fail for reasons unrelated to source.

### Earlier fixes included in this review

- Installation previously depended on manually populated source trees and could
  appear idle while its child installer buffered output. The source declarations,
  checksum-verified acquisition and streamed uv progress now belong to the
  installation entry point. Driver-aware PyTorch/CUDA selection repairs a known
  incompatible wheel pair; it does not treat every GPU failure as a version issue.
- Asset provenance pointed at a developer's Windows checkout. The manifest now
  names pinned remote cup/vase files and verifies downloaded sizes and digests.
  Fetching no longer needs that local checkout.
- GPU IK reached a Linux lazy-loading failure in PyTorch's linear algebra library.
  The narrow repair in `deps/torch_runtime.py` loads that library from the active
  PyTorch distribution and retries the same solve; unrelated errors still surface.
- The recorded success hold default said 0.5 seconds while the runtime enforced
  1.0 second, and configuration changes did not consistently reach termination
  parameters. Both task families now derive runtime and recorded thresholds from
  the same settings, including control-rate rounding. Older task hashes remain
  different and are not rewritten.
- CubePlate passed the unresolved closing-axis value `auto` to the controller.
  Its task configuration now resolves that choice using the same pad/approach
  rule as the cup family, allowing the scripted batch to reach execution.

### CPU regression scheduling

The container exposes 128 host CPU IDs but has a 14-core CPU quota. With no
thread limits, a pytest worker grew to hundreds of threads; the tiny diffusion
training case exceeded its unchanged 420-second bound in the parallel suite.
The same 60-epoch case passed in about 8 seconds with one compute thread.

`tests/conftest.py` now supplies default OpenMP/MKL/OpenBLAS thread budgets for
the test runner and its subprocesses, while honoring explicit environment
settings. Production training is unchanged. The training objective, number of
epochs, loss assertions and timeout were preserved. The ordinary pytest command
then passed that case plus the timeout-contract tests in 6.73 seconds.
The installation-output test also now verifies separate simulation/converter
groups instead of asserting the previous three-group layout.

### Verification and remaining task behavior

Empty-environment installation and repeat installation passed with 39 importable
dependencies; a real Warp scene build and step passed as well. The standalone
converter checks passed ten cases. The complete headless/Warp regression finished
with **2,557 passed, 42 skipped, zero failures** in 975.64 seconds. A final isolated
RTX replay test also passed, and its non-shallow dependency check found all 41
selected dependencies importable, retaining only the two declared metadata
findings.
The skip audit exposed a test-only oversight in the converter migration:
`test_model_file_spawn.py` still tried to import converter native modules in the
main interpreter. Its fixture now checks the real worker and errors if it is
unavailable. Both URDF/MJCF-to-Newton integration cases then passed separately
in 5.82 seconds, covering bodies/joints and texture/UV import. The complete-suite
numbers above precede this guard correction.
A source scan found no other direct-import guard left behind.

Earlier collection checks produced
four successful cube-proxy episodes and four successful CubePlate episodes.
HDF5 readback matched 1,468 state/action rows and 2,936 camera frames. Small
state-only ACT and DP models each trained for 35 optimizer steps and completed a
660-step evaluation without a runtime error, with no task successes.

The USD cup's seed-7 top grasp did not reach its dual-finger load gate.
Inspecting Newton's force-bearing contact points (rather than all contact
candidates) located the load on the finger's slope near the lower cup rim.
The width calculation assumes a nominal rim radius and needs further calibration
for that finger geometry; replay rendering is a separate issue.

The explicit USD side-grasp configuration passed one standard scripted episode in
372 control steps. `examples/configs/move-cup-usd-side.yml` has the same parsed
settings as that run. Side grasping uses the finger's flat face and a different
wall-limited press and load gate derived by the existing task code. No gate was
manually lowered, but the two configurations do not have identical thresholds.
This single result does not establish broad layout or seed coverage; the default
cube configuration is unchanged.


## Workbench tasks and robot profiles (review in progress)

The expansion uses pinned EmbodiedSWE task geometry and OpenTacBench robot
composition as references. Optional asset sets retain source URLs, revisions,
licenses and checksums; all eight sets passed digest verification. Derived
Robotiq assemblies are generated in the asset cache without editing upstream USD
or MJCF files.

### Robots, recording and replay

Four profiles bind arm joints, gripper actions, sensors and tool frames together.
Robotiq retains its passive linkage and equality constraints. Its action adapter
converts jaw half-width to driver angle; recorded driver state remains in radians,
whereas Panda finger state is in metres.

All four profiles passed physical cube grasp, lift, placement and release.
The regression also checks tool FK against the measured tool point, records the
trajectory, and restores every link—including passive linkage—from a recorded
row within 0.2 mm and the quaternion tolerance. The four physical cases and the
binding check passed (5 tests, 478.56 s while collections shared the GPU). This
establishes the manipulation primitive, not every new task on every profile.

Replay previously omitted the carton hinge and passive gripper coordinates.
Schema 2 now retains named articulation joint channels while remaining able to
read schema 1. Replay resolves joint names and converts decoded float64 channels
to float32 before the Warp boundary. The profile's local tool offset reaches
both measured and commanded tool-pose recording.

A failed replay previously wrote complete=true. Completion is now set only after
successful rendering; injected-failure tests cover metadata and teardown.
The 19 replay-tool tests passed.

### Scenery and image handling

Factory scenery is added after physics construction, retaining the workbench
collider. The coincident original table surface and overbright room lights
initially obscured the finish. Matte wood now uses pinned ambientCG colour and
normal maps, explicit UVs, and seeded material/lighting draws. A seed 4 → 3 → 4
check changed the wood patch by 103.68/255 mean absolute intensity and reproduced
the original within 0.331/255, with identical robot joints.
A camera review also exposed the furniture asset's flat yellow finish. Its slab
and shafts now receive separate UV-mapped wood surfaces at the exact source
transforms and dimensions; a regression checks unchanged collision-API paths
and geometry bounds. Metal threads are retained. This is a stage-only change
after physics construction and participates in seeded appearance redraws.

Mixed Warp/OVRTX appearance formerly stopped after the stage-material writer,
leaving Warp unchanged, and reused tracer mesh indices for stage targets.
Both backends now resolve their own targets and receive equivalent random
streams without consuming the caller's generator twice. CPU regressions and
a live two-camera check passed. The image test measures coloured object pixels
against repeated-seed noise; differently decomposed meshes can still receive
different per-mesh colours across backends.

Arrow image decoding formerly converted each byte into a Python integer before
reassembling bytes. A 174562-byte JPEG took 54 ms through that route and 0.36 ms
through a direct buffer copy, with identical output. The reader now handles
uint8, nested and sliced buffers directly. Recording/video coverage passed
133 tests, including JPEG, raw RGB and depth round trips.

### Physical model and task controllers

Missing USD MassAPI caused Newton to ignore intended masses: an egg read
50.4446 g instead of 55 g, and the knife 44.57 g instead of 180 g. A
construction-scoped adapter now supplies missing schemas, preserves existing
schema precedence and restores the upstream writer on failure. Importer tests
cover both mass and density. Videos made before this correction are superseded.

**Egg packing.** Eggs moved before robot contact. Centring each convex support
wall in its own local frame, while preserving its world-space vertices, held
three 55 g eggs upright with less than 0.6 mm XY drift after 120 steps. This
isolates collision-representation sensitivity; its upstream cause remains
unisolated. Lowering the release waypoint from 83 mm to 50 mm addressed an egg
that landed at 52.11 degrees, outside the unchanged 50-degree gate.

Robotiq's longer pads overlapped the low support. A measured third-egg fixture
stopped closing at 21.55 mm instead of 18 mm and lost load during lift. Raising
the Robotiq grasp by 8 mm removed the obstruction. Closing now enters its slow
rate before the source's 21.0794 mm radial surface, including measured centring
error, and reaches its commanded endpoint before lift. Hydroelastic egg contact
ejected the egg in a probe and was rejected. The robot binding also incorrectly
set contact_condim=3 globally; it now preserves task-object rotational friction
and confines source pad treatment to the Robotiq pads. Physical lift, transport,
seating and both Robotiq cube-transfer/replay regressions passed.

Lid control first clears the carton with open jaws before traversing behind the
hinge. The Panda hand approaches vertically from 280 mm. Robotiq turns the hand
90 degrees and uses a 12 mm offset so both pads push the lid face. A high-start
fixture had missed a low-release transition that reclosed the jaws inside the
carton; the regression now starts from the measured low release and passed in
243.79 s. Distinct-pocket, height, tilt, motion and lid gates are unchanged.
Partial resets affect only selected environments and rotate cavity offsets with
the carton.

**Fruit slicing.** Tilted end sections reduced blade/plane alignment to about
0.73/0.66, outside the original 15-degree gate. The controller now follows the
full plane normal and targets the lowest blade edge. Hydroelastic board contact
settled the 900 kg/m^3 pieces below 0.1 mm/s after 120 steps; changing masses or
weld poses had not resolved the initial 0.5–0.85 m/s oscillation. Withdrawal now
captures the knife pose and waits for 75 mm of vertical blade clearance rather
than following a freed piece sideways. Alternating ends inward
(0, 6, 1, 5, 2, 4, 3) preserves support for the last cut. All seven cut gates and
eight-piece containment/settling requirements remain unchanged.

Robotiq table/knife grasp probes required the source-equivalent 50/5 actuator
gains and 2.5 N m limit together with ordinary pad contact; either change alone
left slip or instability. Packing and bulb grasps retain their gentle actuators.
The slicing knife subsequently rotated inside the closed pads before cut seven.
Source pad priority 1 and condim 3 overrode the lower-priority handle's angular
contact. Robotiq slicing pads now use condim 4 and the existing 5 mm torsional
friction length. In a measured elevated-grasp hold, relative drift over 180
steps fell from 4.090 to 0.698 degrees. The physical regression plus document
checks passed (4 tests, 134.46 s); all four complete seven-cut episodes also passed.

An earlier Flexiv/Panda slicing episode produced a non-finite live Jacobian
after 2419 rows. Pre-step joints/objects were finite, but the recorded tool FK
was evaluated after physics, so this ordering does not locate the origin.
A 420-step state reconstruction and 10000 FK queries did not reproduce it.
Both a diagnostic rollout and the ordinary production rerun passed. The
original numerical cause remains unisolated.

**Bulb assembly.** The source thread starts 4 mm above its root. Starting the
root another 4 mm above the bench caused an 8 mm fall; the supported reset now
places the root at -4 mm. Panda/Robotiq reset/support regressions passed
(2 tests, 68.45 s). Closed turns capture the grasp transform once rather than
recapturing it each step, which had accumulated about 22 mm of sideways drift.

Ordinary thread contact held a supported fixture but stalled real insertion at
32.3 mm even with a 512-voxel SDF; it was rejected. The bulb retains hydroelastic
source threads with implicitfast. The same measured retreat fixture exceeded
its bounds under explicit Euler (0.95 mm displacement and 5.82 degrees of tilt).
An intermittent retreat failure persisted:
solver-buffer clearing and deterministic contact sorting did not repair the
measured fixture. Refreshing contacts at every integration substep passed all
180 retreat steps with about 0.012 mm displacement, keeping actuator frequency,
timestep and the original 0.3 mm / 2-degree bounds. The adapter is scoped to the
bulb environment and restores the manager on teardown. This adds collision
work; the two physical regressions and scope/document checks passed (20 tests).

Instant opening disturbed a measured Flexiv/Panda bulb by 0.545 mm and roughly
4 degrees; a 0.5 mm/control-step opening ramp reduced those values to 0.0531 mm
and below 0.14 degrees. The comparison supports reduced release disturbance,
not a full explanation of the original numerical ejection. Both regrips and
final release use the ramp and hold the tool before retreat.

Robotiq's return path reused the first placement's world-space offset, leaving
the hand roughly 18–20 mm off the current bulb axis. Direct recentering while
descending also disturbed the bulb. The controller now aligns at the measured
clear hover, waits for pose agreement, descends to a frozen axial grasp pose
and closes. The measured-state regression in
tests/integration/test_workbench_bulb_return.py failed with the previous
controller. The corrected return stayed within the original 12-degree tilt
bound and 5 mm of the supported position; 24 related checks passed.

Subsequent Robotiq episodes slipped during the first turn, before returning.
The [MuJoCo contact mixing rule](https://mujoco.readthedocs.io/en/stable/modeling.html#contact-parameters)
selects higher-priority pad dimension/friction over the glass settings.
BulbCfg now gives only Robotiq pads condim 4 and the existing 5 mm torsional
friction length, retaining hydroelastic geometry and gentle actuator gains.
The elevated-grasp regression in tests/integration/test_workbench_bulb_grip.py
rotates the real wrist around the measured closing axis: the old material
exceeded 2 degrees of relative slip at step 42. The corrected wrist moved more
than 10 degrees while slip stayed below 2 degrees. Grip, return and associated
checks passed (27 tests, 557.60 s with concurrent simulations), and a 1200-step
reset-to-second-turn diagnostic passed. Stronger actuation with point pads
toppled during release and was rejected. No controller writes object poses or
wrenches. Complete episode coverage is reported below.

**Four-leg table.** Threads use ordinary contact with source SDF/triangles and
2 mm pitch; shafts and Panda pads retain hydroelastic contact. Robotiq uses the
source-equivalent actuator and ordinary pad combination described above.
The initial 900 s horizon ended before the fourth leg completed insertion:
three legs seated at 5465, 13361 and 20117 steps, and the fourth still needed
about 10 rad at step 25421. The horizon is now 1200 s / 36000 steps with the
same controls, geometry and acceptance bounds.

One complete assembly then relaxed about 2 micrometres beyond the original
12 mm seating boundary after a weld engaged. Engagement now requires 0.1 mm
of depth margin inside that boundary. It captures the measured relative pose,
without teleporting a leg; final success still uses the original boundary.
The revised Franka/Panda assembly and its full video passed.

The Franka/Robotiq table episode completed two legs, then lost its third leg
during a regrip. The next turn began with about 4 degrees of shaft tilt: the
thread stalled after roughly 0.2 rad while the hand kept rotating, then drifted
24-31 mm off the shaft. Restoring that recorded state reproduced more than 5 mm
of sideways slip at control step 53. Neither adding pad torsional contact nor
capturing the grasp transform eliminated it. Holding yaw while aligning the
shaft first allowed the same contact model to turn 4.21 rad with at most
0.202 degrees of tilt through the turn and opening.

The table controller now waits for shaft tilt below 0.5 degrees, planar
alignment below 1 mm and angular speed below 0.02 rad/s for ten consecutive
samples before each turn. It corrects the pose through arm actions, with no
object-state writes. Contact materials and task success bounds are unchanged.
The measured-state regression in
tests/integration/test_workbench_table_regrip.py failed before this change and
passed afterward with the controller and document checks (13 passed).
The subsequent Franka/Robotiq rollout completed its third connection at about
20142 steps, with 37.75284 rad of measured rotation and about 11.88 mm seat depth.
The control design was split into its existing protocol, scripted and assembly
sections to preserve the document size limit.

A separate fourth-leg placement failure occurred before threading. The source
shaft extends 10 mm below its origin and the stud rises 35 mm above the slab
origin. The 40 mm placement waypoint allowed an offset shaft to strike the stud
tip. In the recorded handover, the shaft was about 27 mm off centre and its
lower collision bound was 3.216 mm below that tip. The hand then slid along the
blocked shaft. Capturing one grasp transform limited slip but did not clear
the obstruction; lifting before centring allowed a physical turn and release.

A 55 mm command alone was insufficient: a pickup replay left only 3.196 mm of
actual clearance, below the 5 mm check. Initial placement now uses that waypoint
and confirms the measured leg-origin height within 1 mm, with vertical speed
below 0.01 m/s for ten samples, before lateral alignment. It holds the hand's
world height during alignment so that sag does not accumulate into the target.
Later regrips keep their current thread depth. Contact materials and final
acceptance bounds are unchanged.

The measured-state regression in tests/integration/test_workbench_table_entry.py
checks the source collision bounds, intact closed-hand grip, a physical turn
and opening. It failed on the old implementation; the entry, third-leg regrip,
controller and document checks then passed together (14 passed, 226.35 s).
A new Franka/Robotiq full episode is running. The other table episodes began with
the previously loaded alignment-only implementation; they are separate
fixed-code runs, not evidence retroactively assigned to the clearance correction.
Earlier delivered table videos describe the preceding baseline.

To cover the revised entry across the other profiles without assigning it to
their already-running code, separate physical checks restore each profile's
measured fourth-leg placement: Franka/Panda step 20631, Flexiv/Panda step 20228
and Flexiv/Robotiq step 19089. On the current entry implementation, they measured
9.2326, 8.9962 and 8.9940 mm of source-derived shaft/stud clearance and completed
a real turn and opening in 114, 191 and 125 steps, respectively. The first three
connections remained intact. Together with the Franka/Robotiq regression, this
covers the changed entry phase on all four profiles; these bounded fixtures are
not additional complete-episode passes.

### Renderer and regression repairs

The first expanded cheap suite exposed USD-only asset assumptions, stale OVRTX
capability assertions and an oversized control module. Native MJCF/material
sets now have coverage, rendering tests check stage routing, and gripper
operations moved to control/scripted_gripper.py without behavior changes
(99 related checks; 2573 in the broader cheap run).

Five tactile failures came from reading nconmax on a coupled wrapper rather than
its rigid sub-solver. Allocation now reads the rigid configuration and preserves
solvers without that field; all six tactile cases passed in 505.72 s.
RTX image tests use the same 64 render-only warmup frames as replay and assert
that physics does not advance. Colour/lens thresholds are unchanged.

An RTX tiling worker exited with native signal 139. Output handles retained the
renderer beyond device_guard; releasing normal-path handles alone was not
enough. A retained exception reproduced destruction outside the guard, and a
reference cycle delayed destruction past it entirely. Probe and production
cleanup now explicitly invoke destroy(), or the installed wheel's idempotent
finalizer when that API is absent, while holding the guard. Both new failure
regressions failed before the change; all 24 focused lifetime, guard, context
and real-tiling checks passed. Native traces are retained outside pytest capture.

The subsequent complete suite passed 2717 tests, skipped 9 and had no native
worker loss (1473.24 s). It included contact refresh and explicit RTX teardown,
but preceded the later recording-reader and contact/regrip regressions. Skips
cover unavailable Taccel resources, the Isaac Sim application backend, and an
inapplicable orthographic-lens angle test. A fresh complete suite remains due.

### Recording and video performance

Video export's CLI read the entire source for its status message and then read
it again in the selected writer. Both whole-run and per-episode regressions
reproduced this. Status now uses the writer's video metadata, leaving one source
read to the writer. All 22 video-export tests plus three document checks passed
(8.09 s), as did CLI help; frames and invocation are unchanged.

The 30205-step table replay exposed quadratic chunk assembly: every new entity
chunk concatenated and sorted its accumulated channel. The reader now groups
chunks by entity, assembles each once, sorts only when needed and releases the
source chunks after assembly. Numeric data and image payloads share the same
permutation; duplicate steps and width changes are still refused.

On identical synthetic input (2000 chunks, 30000 rows, 74 float64 columns),
assembly fell from 13.3603 s to 0.00819 s with identical output SHA-256.
This is assembly cost, not whole-file throughput. The actual table archive read
in 49.97 s with 2.54 GiB peak RSS. All 196 recording, recording-export, video,
replay and document checks passed (10.23 s), including eight new ordering and
refusal cases.

### Complete episodes and delivered videos

Each entry is one complete seed-7 episode with independent recorded-state
checks against the original final bounds. It is execution coverage, not a
success-rate estimate across layouts. Final observations precede physics:
readback checks 14 recorded hold samples for bulb and 22 for the other tasks;
runtime supplies the terminal hold sample.

| Profile | Eggs/lid steps | Seven-cut steps | Bulb steps | Four-leg table steps |
| --- | ---: | ---: | ---: | ---: |
| Franka/Panda | 1837 | 3388 | 8328 | 29222 |
| Franka/Robotiq | 1664 | 3386 | 11422 | Under review |
| Flexiv/Panda | 1906 | 3391 | 8320 | 26842 |
| Flexiv/Robotiq | 1557 | 3391 | Pending | 29500 |

Packing readback found three distinct occupied seats and a closed lid for every
profile. Final egg tilts were 12.53/9.40/7.45 degrees (Franka/Panda),
14.29/22.46/5.48 (Franka/Robotiq), 5.37/17.25/14.42 (Flexiv/Panda), and
13.03/13.61/14.33 (Flexiv/Robotiq). Maximum final-hold egg speeds were below
0.00081 m/s. Slicing readback found all seven cuts and eight contained pieces;
maximum final-hold speeds were 0.06873, 0.04722, 0.06861 and 0.06464 m/s in the
same profile order, below the unchanged 0.1 m/s limit.

The revised Franka/Panda bulb controller passed 8328 steps: final seat height
26.99684 mm, accumulated turn 13.14297 rad, maximum angular speed
0.0000200 rad/s, and released jaw half-width 39.99945 mm. Its updated RTX video
is queued after the remaining collectors release their resources.
Franka/Robotiq bulb assembly passed 11422 steps. Its independent 14-sample
release audit measured 26.9963 mm seating height, 13.1490 rad accumulated turn,
2.94e-6 rad/s maximum angular speed and 41.1867 mm jaw half-width.
Flexiv/Panda bulb assembly passed 8320 steps. Its 14-sample release audit
measured 26.99665 mm seating height, 13.14623 rad accumulated turn,
0.0000967 rad/s maximum angular speed and 39.99910 mm jaw half-width.
Flexiv/Robotiq reached 13.09258 rad of thread rotation and 27.01744 mm seating
height, then exhausted the original 12000-step (400-second) budget during its
next normal regrip. No recorded sample crossed the 27 mm success boundary:
this was not a prematurely latched final release. A measured final-state probe
completed a further physical turn and release with the original controller and
acceptance predicate after 120 closing steps and 79 controller steps. That
probe initializes a recorded state and is not a complete-episode pass.
The shared episode, controller and README budget is now 480 seconds / 14400
steps, allowing the slower profile's clearance and regrip waits. Geometry,
contact parameters, integration step and success bounds are unchanged.
A new full reset-to-success rollout is required before marking this case passed.

The pending Franka/Panda bulb and table replays retain their collection-time
400-second bulb episode and 40 mm table placement setting explicitly in their
review sheets. Both rebuilt geometry manifests exactly match their recorded
specifications (9f1355c4fc1a3617 and 9ef00b7238ed73b2); the production replay
identity gate is unchanged. New collection defaults are not applied to old data.

The Franka/Panda alignment-fixed table rerun completed in 29222 steps (revision
48ab9461, placement setting 40 mm). Its 22-sample release audit found seat heights
11.89571, 11.90213, 11.90449 and 11.88487 mm, turns 37.69308, 37.73213, 37.66771
and 37.75277 rad, and released jaw half-width 39.99978 mm. This is the source
for the queued replacement mainline table video. The later entry change was
checked separately on its measured fourth-leg placement.

The earlier Franka/Panda table baseline's four seat heights were 11.87737, 11.88742, 11.90814 and
11.88728 mm; turns were 37.7711, 37.6912, 37.6737 and 37.4447 rad.
All connections were active and the released jaw half-width was 39.99975 mm.
Flexiv/Robotiq completed all four legs in 29500 steps with the alignment-only
controller revision (48ab9461, placement setting 40 mm). Its independent 22-sample
release audit found seat heights 11.88099, 11.88404, 11.89612 and 11.88886 mm,
turns 37.72421, 37.90038, 37.68739 and 37.69555 rad, and released jaw half-width
42.36859 mm. All four original seating, alignment and settling conditions passed.
The newer entry phase is covered separately by its measured-state check above.

The Flexiv/Panda alignment-fixed rerun completed in 26842 steps (revision
48ab9461, placement setting 40 mm). Its 22-sample release audit found seat heights
11.90009, 11.87660, 11.89246 and 11.88050 mm, turns 37.67499, 37.79121, 37.68178
and 37.80919 rad, and released jaw half-width 39.99960 mm. The newer entry is
covered by the separate measured-state check above.

The Flexiv/Panda baseline also completed all four legs in 26209 steps. Its
22-sample readback found seat heights 11.88945, 11.87876, 11.89530 and
11.88083 mm, thread turns 37.6903, 37.7597, 37.6751 and 37.7790 rad, and
released jaw half-width 39.99957 mm. Both table baselines predate the
alignment-gated turn controller; fresh four-profile validation is running.

All four packing profiles have full 960x720, 30 fps videos, with frame counts
matching the table. Mainline slicing has 3388 frames and table assembly 30205
frames (1006.83 s). The currently delivered mainline bulb video has 8293 frames
from the preceding accepted controller episode; replacement from the 8328-step
rerun is pending. Full decoding, contact-sheet inspection and local/server
SHA-256 comparisons passed for every delivered video. A labelled four-panel
packing comparison has 1906 frames at the original 30 fps simulation speed;
shorter episodes explicitly hold their final frame. Independent profile videos
remain available beside it.

### Scheduling evidence and remaining verification

A bounded comparison used two identical table scenes, each with 40 warmup and
120 measured steps. Ordinary concurrent CUDA took 23.82/23.54 s versus
15.68/15.69 s under private MPS (1.52x pair throughput). Maximum joint
differences were 4.51e-5 rad and object-pose component differences 1.77e-5;
the modes were not bit-identical. Long-run validation then failed: two table
clients exited with signal 11 and later clients reported CUDA 807. No OOM kill
occurred; the native cause remains unisolated. Private MPS was retired after
normal client termination timed out. Remaining reviews use ordinary CUDA;
the failed batch contributes no acceptance coverage.

The latest full-suite attempt stopped at 2447 passes, five skips and one RTX
failure. Its unchanged 72-second frame deadline expired while the renderer
logged geometry loading suspended for low available system/GPU memory.
Teardown waited until loading resumed. Four paused physics collectors still
retained RAM and GPU contexts; no OOM kill occurred. They resumed automatically.
This attempt is not a passing regression. Remaining collections, the updated
bulb video and the next complete suite are now scheduled in that order, so the
preceding processes release their resources before RTX/full-suite validation.
No timeout, assertion or rendering-quality limit was relaxed.

Six bulb/table profile episodes remain pending. The current bulb controller
SHA-256 is 432bfc702698f87b56ec08d263cf3cd720746863aa21c3c07703450a730a3001;
the Robotiq bulb material configuration is
884e9f41a36ac959a3d1b82bdacc347dfb4881ebad951440f1c052223caece1b.

## Phase-one implementation — 2026-10-01

Start: 2026-10-01 15:22:41 UTC; deadline: 2026-10-02 15:22:41 UTC.
The 24-hour wall-clock budget includes downloads, tests and waiting.
Priority: protocol/synchronization, RGBD and visible-depth point clouds, ACT/HDF5
small closed loop, explicitly defined contact force; bounded asset, audio and
table-efficiency work follow. The final two hours are reserved for integration.
Use the existing RTX 4090 and Apiecehann worktree. Existing uncommitted changes
and paused review processes are preserved; historical checks are not new evidence.
This section records actual phase-one results as they become available.

Phase-one measured checkpoint (2026-10-01 16:34 UTC):
- New uv environment installed using the existing package cache after the uncached
  PyTorch download proved slow. Dependency check: 8 passed, one known Warp-version
  warning. Full headless zero-action episode: 660 steps, 42.7 s wall, 22 s simulation.
- RGBD/pointcloud/force collection: seeds 100..109, 10/10 scripted successes,
  2,583 frames; original sample acquisition times retained, maximum camera age
  0.100 s, first force sample after reset explicitly invalid.
- Matched ACT pilots: 8 training/2 validation episodes; 520 optimizer steps each,
  seed 42, joint absolute actions, policy+force vectors. State, RGB, and RGB+depth+
  pointcloud each achieved 0/5 on independent seeds 200..204 (22 s per episode).
  These are engineering-loop passes and policy-performance failures, not a
  generalization result. The fit loop's hard-coded policy group was a pre-existing
  consumer bug exposed by force input; named-group partition fixes fit/evaluation.
- Six Poly Haven source models and eight ambientCG 2K PBR sets were downloaded
  and hash-pinned. Source USD staging paths are repaired only in derived layers.
  CPU Warp RGBD previews at seeds 0,1,2 see all assets. Same-seed arrays match;
  changed lighting/material selection leaves depth bit-identical. Warp diffuse
  rendering does not validate full PBR normal/roughness/metallic shading.
- Historical Franka/Panda IKEA seed 7: 29,222 steps / 30 Hz = 974.07 s simulation,
  14,867.871 s wall. New 300-step no-camera probe: 34.86 s wall, 32.60 s in
  environment stepping, 1.47 s in the controller. New 180 s baseline queued.

Phase-one integration checkpoint (2026-10-01 17:18 UTC):
- The depth convention is calibrated against native rendered plane/box/moving-camera
  scenes, rather than inferred from an ambiguous sensor field name. Real errors
  were below 0.3 micrometres against a 2 mm predeclared tolerance. The independent
  1 kg contact calibration measured 9.81 N in X and Z with error below 1 micronewton
  against a 3% tolerance; no-contact, release and reset returned zero.
- The three failed ACT variants never achieved a sustained grasp/lift. Across
  seeds 200..204, the maximum lift was below 6 mm. On five archived rows, the
  restored multimodal checkpoint produced bit-identical actions for uint8 RGB
  and runtime RGB/255. Replacing one sensed group with zeros changed maximum
  action components by 1.100 (RGB), 0.00916 (depth), and 0.00302 (points).
  These sensitivity checks demonstrate consumed inputs, not useful learned features.
- Force opt-in exposed an existing broad Robotiq contact-path match: four bodies
  were returned although the declared observation names two finger pads. The new
  force publisher resolves unique robot-profile body names and excludes extras;
  missing/duplicate required names fail explicitly. All three alternate profiles
  then loaded, moved and recorded 90 control steps / 3 s, with 89 valid force rows,
  finite RGBD/point arrays and a maximum camera age of 0.0667 s. No complete task
  success is claimed for these bounded checks.
- The tabletop scene passed a real seed-100 CubePlate episode: 261 steps, 8.7 s
  simulation and 28.7 s wall. Imported meshes and eight PBR sets have source URLs,
  CC0 licenses and content hashes; Warp's shading remains diffuse-only.
- IKEA seed-7 baseline and the measured-grip variant both timed out at 180 s.
  The baseline attached 0/4 legs; the variant attached leg 0 at 153.97 s and
  began leg 1. Leg-0 regrip time fell from 67.73 to 36.37 s by ending only after
  the unchanged slow closing ramp reached its endpoint and both measured loads
  exceeded 2 N for 10 ticks. Wall times were 687.27 and 701.00 s: no wall-speed
  gain. Physics consumed 648/663 s, and rotation/unwind remain the main simulation
  bottleneck. Further reduction needs an independently validated faster turn/return
  trajectory, not a shorter success hold or teleportation. No further full table
  replay was queued in this bounded attempt.
- Clatter's Linux 0.1.4 CLI produced audio but hides the seed parameter. Its
  trimmed runtime ignored startup hooks: an initial identical-file check compared
  help text, not PCM, and was explicitly corrected before acceptance. The final
  route builds a minimal .NET 8 CLI with untouched upstream Core sources at
  79cac6cbe3f7c452ba28b56c7da4a0124ad04806. The official SDK archive was SHA512
  verified after a slow-download workaround; no third-party binaries were edited.
  The minimal build and seeded nonzero event call completed inside the 45-minute
  Clatter window, so the fallback oscillator was not implemented.
- A real Newton cube/plane event at 0.291667 s drives the 3 s, 30 fps audio clip.
  Offline replay is sample-identical; WAV is 44.1 kHz mono int16, placement error
  11.338 microseconds (half a sample), peak 12.69%, synthesis 0.128 s wall.
  CPU capture/render, including first kernel compilation, took 49.55 s.
  Clatter fixes the first event's amplitude independently of its speed; the adapter
  explicitly applies closing_speed/(1 m/s), then fixed gain, so waveform energy
  scales with speed squared. This is uncalibrated excitation, not acoustic fidelity.
  Numeric/video alignment is checked; subjective listening is not verified.
  A strict half-sample assertion exposed floating-point subtraction at the tie;
  a 1 ps arithmetic allowance preserves the half-sample criterion.
- Source changes to existing tactile implementations and historical paused jobs
  remain outside this task. No remote push or merge has been performed.

### Phase-one regression and matched-budget follow-up (2026-10-01 18:03 UTC)

The first serial full suite completed with 2,786 passes, 8 failures and 9 skips
in 2,625.79 s. The new audio half-sample assertion and three example-contract
failures were repaired; targeted checks passed (2 audio, 179 example, 3 archive).
The archive additionally refuses a dtype that differs from its declared sensor.
OVRTX appearance/replay passed in a fresh process (2 tests, 52 s) and after the
new audio/force/archive cases (9 tests), but stalled in the complete process.
No claim of full-suite RTX lifecycle stability is made.

Read-only import ablations restored eight initially clean task files from the
starting HEAD and reversed the phase-one edits in the initially dirty scene,
workbench spec and IKEA controller, without changing production files. The
Robotiq table test still reached approximately 3.732 rad rather than its required
4 rad. The bulb test passed once with these paths and failed on repetition;
its pre-phase behavior is itself unstable. These findings do not establish a
complete initial-tree baseline or resolve either legacy contact regression.

Both the normal and new uv environments now pass 8 dependency checks with one
reported metadata-warning category. The new environment also completed a real
RGBD/point/force CubePlate collection: seed 100, 261 steps, 8.7 s simulation,
23.0 s loop wall, success, and HDF5 output under the unchanged spec hash.

The 520-step ACT pilot was still learning (multimodal validation loss fell from
0.4425 at epoch 4 to 0.3221 at epoch 8). Allocate up to 45 minutes of spare budget
to one matched 5,000-requested-step follow-up for all three variants: same 10
episodes, 8/2 split, each variant's model, optimizer, seed 42 and evaluation seeds 200..204.
Whole-epoch execution will give 5,005 updates. Keep every evaluation result.
This is an exploratory small-data follow-up, not a new independent benchmark.
Preserve time for the final full regression; no further asset, audio or IKEA
extension is planned.

The matched follow-up completed all 15 evaluation trials by 18:30 UTC, within
its 45-minute allocation. Each model received 5,005 updates; validation-selected
state/RGB/multimodal checkpoints scored 0/5, 1/5 and 0/5. RGB seed 201 succeeded
after 277 steps (9.233 s simulation); every other trial timed out at 660 steps.
Best validation losses were 0.14191/0.18508/0.20479; joint MAEs were
0.01557/0.02489/0.02723 rad, separately from gripper-command MAEs
0.09596/0.10532/0.11162. Training walls were 190.8/217.3/235.1 s and evaluation
loop walls 258.1/229.7/256.2 s. All seed outcomes, selected checkpoint hashes,
learning curves and complete RGB/multimodal videos are retained in the delivery.
The original 520-step results remain as the initial budget comparison.

Visual review caught an inspection-only clock-label defect: episode time 0
was displayed beside global simulation acquisition time 1.8 s. Stored timing
was correct. The inspection tool now shifts sensor times by the recorded
episode origin, rejects inconsistent clocks, exports both decision clocks in
CSV, and records the origin in JSON. The actual sample was regenerated and
its first frame visually checked (both displayed times are 0).

The three variants share ACT core dimensions, not total parameter count: RGB
and metric encoders add parameters. The budget comparison controls data, optimizer
steps and the ACT core, and does not establish a parameter-matched modality result.

Remaining work estimates (planning figures, not completed checks):
- Investigate Robotiq leg rotation shortfall and intermittent bulb stability:
  1-2 h of instrumented contact/pose diagnosis, plus the full regression.
- A larger demonstration set and predeclared multi-seed policy comparison:
  1-3 h for a small follow-up; no modality benefit is established yet.
- Faster constrained IKEA twist/return trajectories: 2-4 h per diagnostic
  iteration; the bounded first-phase 180 s attempt is complete and failed.
- Full normal/roughness/metalness rendering validation on a PBR backend:
  1-2 h. Current Warp diffuse evidence does not cover these channels.
- Human listening against the contact video: about 5 minutes. Physical
  acoustic calibration needs reference recordings and is a separate task.
- Clean-checkout installation validation with caches: approximately 30-90
  minutes, plus uncached download time; dependency-lock migration remains open.

### Final phase-one regression and delivery — 2026-10-01 19:15 UTC

The final serial suite completed with 2,801 passed, 1 failed, 9 skipped and
14,848 warnings in 2,478.16 s. Only the Robotiq table-grip case failed:
3.7320554 rad versus its unchanged >4 rad assertion after 450 control steps.
Its pre-phase-path ablation also failed near 3.732 rad. This identifies an
unresolved contact regression without claiming a complete clean-tree baseline.
OVRTX appearance/replay and the intermittent bulb case passed in this run;
neither is described as a diagnosed root-cause fix. The earlier RTX failure
log reported geometry loading suspended for low available memory. Lightweight
sampling during the final run recorded resource usage; no other training or
physics job from this phase ran alongside it.

After full-suite collection, the inspection clock fix received two additional
regression cases (nonzero simulation/episode offset and disagreeing sensor
clocks). Those cases plus documentation guards passed: 20 tests in 6.43 s.
The delivered local HDF5 was independently read back (261 rows, 49 state,
8 action channels, three 64x64 sensor arrays with valid masks and timing).
All three HTML pages have valid relative links; the browser decoded all 14
media elements, including every RGB/multimodal seed video at simulation speed.

The independent fit/evaluation named-group fix was saved as ce62108, carrying
its two regression tests and module documentation. Its three paths were clean
at entry; no pre-existing edits were staged. The full suite's sole remaining
failure concerns the separately reproduced table controller case. The wider
multimodal integration remains in the existing worktree, alongside the 234
initial dirty entries, and is not represented as a fully accepted repository
version. No push or merge was performed. The delivery records selected
checkpoint hashes and a post-experiment source/configuration fingerprint.

Historical paused jobs are preserved. This phase's training, evaluations,
artifact encoding and regression jobs have completed. Audio subjective
listening, full PBR shading, a clean-checkout install, robust learned grasping
and the 180 s complete IKEA task remain outside the passed scope.


## Native-resolution phase-one presentation

The phase-one galleries enlarged 64x64 policy RGB and 320x240 tabletop video.
Decoded media confirmed those dimensions; all 14 diffuse asset maps were already
2048x2048. The asset import was not the resolution bottleneck.
The presentation branch of `tools/replay_render.py` checks the source task spec,
then renders recorded poses at a 2048-pixel long edge into H.264 CRF 16 MP4s.
Camera placement, aspect ratio, frame rate and recorded episode outcomes are preserved;
original observations and checkpoints remain unchanged. It writes presentation, not a new dataset.
The 12 completed videos contain 6,739 frames. Full decoding verified their dimensions,
frame counts, durations and nonempty moving images; first/midpoint/final-frame inspection
confirmed the tabletop and successful RGB trial. Seven local HTML pages passed link
and browser media checks. Targeted replay/document checks: 42 passed.
The existing raw diagnostic panels remain labelled with their 64x64 sensor resolution.
See `docs/11-recording` §14 for the reusable command and presentation limits.
Full serial regression after this change: 2,812 passed, 1 failed, 9 skipped
in 2,421.21 seconds. The remaining failure is the same pre-existing Robotiq
table-leg rotation test, `tests/integration/test_workbench_grip.py`:
`test_robotiq_lifts_and_turns_the_table_leg_without_a_contact_impulse`.
No additional failing case appeared relative to the previous complete regression.


## Phase-one review improvements — 2026-10-03

The requested scope covers presentation, physical contact and reproduction.
Policy fitting and evaluation remain deferred; existing checkpoints, observations
and outcomes are retained.

The original overview now has a native 2048x1536 grasp closeup. The presentation
profile specifies fixed light direction and enables Warp shadow rays. Both
views use the original recorded poses, 30 Hz clock and CRF 16 encoding. The first
24 delivered videos decoded completely (13,478 frames), with unchanged source
hashes and outcomes. Browser checks cover synchronized playback, seek, frame
step, speed, outcome/seed filtering and the narrow-screen layout. Five new
scripted expert references use seeds 200–204; all succeeded, and their recorded
initial cube and goal positions exactly match the existing policy trials.

The Robotiq contact expression matches additional linkage bodies. Consumers
previously treated the raw sensor width as two jaws: extra zero loads prevented
the regrip gate, and the magnitude kernel could write beyond its two-column
output. Force observations, controller magnitudes and captured kernels now
resolve the two profile-declared finger names. Extra and reordered matches have
regression coverage. The table-grip failure's 3.732 rad was separately reproduced:
entry clearance delayed the turn inside the original 450-step window. Robotiq's
yaw target now reaches 4.2 rad at 1 rad/s with the existing joint, wrist and
clearance guards. Panda retains its 0.7875 rad/s trajectory; a blanket 1 rad/s
change failed the 180 s seating check and was not retained for Panda.

Exact simulation and converter version sheets feed the existing installer and
are checked in fresh Python processes. A fresh exported source tree and new
Python 3.12 virtual environment exposed the PyTorch-index issue: using that
server as the default hid pinned generic dependencies absent from its mirror.
The explicit uv torch backend now binds PyTorch while generic dependencies use
PyPI. Installation and exact-version checks passed (8 checks OK, one documented
upstream Warp/USD metadata warning). IsaacLab's pinned archive was fetched and
checksum-verified; cuRobo, robot assets and package caches were explicitly reused.
This is a Linux/CUDA 12.8 version profile, not a universal uv.lock or wheel hash lock.

The bulb return regression intermittently failed before hand contact.
Instrumented traces contained only bulb/socket contacts at the tipping instant;
the supported fixture failed three consecutive baseline trials. Pressure-centre
anchors passed instrumented probes but still failed two of three ordinary
tests; friction moment matching failed all three. Collision ordering alone
also failed, while solver-wide determinism exceeded the upstream signed-32-bit
allocation limit. These options were not retained.

Bulb thread/socket pairs now use the existing rigid point-contact path, as
IKEA threads do. This changes their contact representation while preserving
the concave thread meshes, stiffness/damping/friction, controller and success
thresholds. Other bulb surfaces retain hydroelastic grasp contacts. The
original return regression repeats three times; full bulb assembly success
is a separate, unclaimed outcome. These measurements isolate the instability
to this thread-support configuration, not a proven defect in Newton in general.

Fresh-environment validation additionally completed a successful 261-step
CubePlate RGBD/force recording and decoded both native presentation views.
The retained Panda controller assembled 1/4 IKEA legs in 180 simulation seconds,
with first attachment at 153.43 s and 691.09 s loop wall time; the complete task
still timed out. No learned policy was retrained or reevaluated.

Final review regression: 2,835 passed, 9 skipped,
zero failures in 1,772.96 s with two workers. The three bulb-return
repetitions passed in both the isolated contact-model trial and the complete
suite. The dependency CLI test now checks the explicit CUDA backend and
absence of a default PyTorch mirror, matching the fresh-install fix.
All 34 delivered native videos decoded completely (16,024 frames). Browser
checks cover both views, filters, frame stepping, fullscreen, and holding
the shorter reference's end during pause/resume and replay.
The accepted integration includes the pre-existing phase-one worktree
changes required by these tasks. Temporary probes, run outputs, model
weights and third-party caches are excluded from Git. No push was made.


## Physical interaction implementation — 2026-10-03

The added Franka/Panda references cover friction pushing, a passive spring button,
a real round-hole insertion, an unwelded original thread cycle and a passive
drawer. They use the existing task, controller, recording and replay interfaces.
Their object measurements are privileged scripted-reference inputs, not a trained
policy or a validated wrist F/T sensor.

Pushing initially entered descent before the hand reached its upright approach
pose; seed 8 then failed to contact the block correctly. The controller now gates
descent on measured position and orientation and gates pushing on measured height.
The configured block mass reaches the loaded body, and the painted goal follows
the configured target. The free-slide test checks Coulomb stopping distance under
two baseline-mass friction values and a separate heavier-block case, including
the actual loaded mass.

The button is driven by hand contact against a constant-rest passive spring.
Its static calibration compares summed vertical finger reactions with spring
and damper force minus plunger weight. The drawer's USD drive API explicitly
declares zero stiffness and passive damping; moving the handle outward gives the
open fingers clearance from the cabinet wall. Both mechanisms receive only robot
actions during a rollout. The peg socket retains its hollow collision mesh.
Independent drops distinguish its real floor from its solid off-axis annulus;
the full insertion reference withdraws before released acceptance.

The standalone fixture originally retained stud_0, while the inherited slot-0
controller targets stud_1's local position. The wrapper now retains the matching
original collision stud. A geometry regression checks that correspondence.
Entry-referenced measured rotation and axial advance establish engagement;
the signed lead error is latched before removal. Released retention requires
both finger and palm contact to be below threshold for the held interval.
The fixture contains no weld. Normal and halved solver substeps pass independent
spring-return, peg floor/wall and released-thread support checks.

The original seed-7 full table reference completed four attachments in 794.7
simulation seconds. Its phase counts identified unloaded wrist return and
regripping as substantial costs. The revised controller returns through the
unloaded rotation in 80 nominal ticks instead of 160, while measured angular
error and speed gate early regripping; the original 160-tick upper window remains.
The free-space finger ramp is faster while its slow contact ramp and force gate
remain unchanged. Loaded Panda/Robotiq twist rates and all seating, rotation,
alignment and fixed-connection conditions remain unchanged.

Native replay uses the recorded poses at a 2048-pixel long edge and 30 Hz.
The annotation tool preserves every frame and adds an overview, recorded outcome,
simulation clock, motion curves and the larger named-finger contact resultant.
Spring-law force is labelled separately. Thread motion panels use an explicitly
marked entry-relative region so millimetre-scale advance remains readable.
Their blank approach/withdrawal intervals do not denote zero motion.
The output is fully decoded to check its frame count.

The native-presentation branch previously compared a camera-free recording with
the full spec of a camera-enabled replay, then required stored frame views.
This rejected valid two-step collections. It now uses the existing geometry hash
and declared-view contract for explicitly state-only sources, before changing
presentation cameras; ordinary sources keep the full-spec gate. Regression cases
retain the source config and reject missing or changed geometry and missing views.
The original trajectories and episode outcomes are not rewritten.

The improved seed-7 full table rollout completed all four legs in 680.033 s
of simulation (20,401 steps at 30 Hz), compared with 794.700 s for the original
controller: a 14.43% reduction in this paired case. Phase counts from run_task's
timing output show unloaded return decreasing from 256.0 to 168.8 s and regrip
from 214.9 to 180.77 s. Loaded twisting took 203.53 s versus 198.6 s. All four
recorded attachment flags remained set; first-attached and final recorded poses
satisfied the unchanged seating, angle and speed bounds. The run loop took
3,458.17 wall seconds under shared resources. Baseline wall time includes an
intentional pause and a different logging schedule, so it is not a throughput
comparison. This is one paired Franka/Panda case, not a general success-rate claim.

The first expanded full regression finished with 2,865 passed, 9 skipped and
one failed existing RTX replay test. Its subprocess logged suspended geometry
loading due to low available memory and then the unchanged 72 s renderer timeout.
All new physical checks and workbench regressions passed. The exact RTX case
passed alone without source changes in 29.23 s. This supports a resource-contention
explanation; it does not establish a renderer defect or excuse the failed run.
A second two-worker regression ran after simulation and video jobs had ended.
Its existing RTX tiling case
`test_one_context_draws_two_single_camera_products_through_their_own_cameras`
lost its worker. The remaining workers then waited in xdist's next-test queue
while the master waited for messages, confirmed by read-only process stacks.
The GPU was idle and no progress remained, so SIGINT ended that run with
2,860 passes, nine skips, one crash failure and five tests still unreported
after 2,158.16 s. Its peak observed GPU usage was 10,502 MiB; cgroup memory peaked
at 52,334,518,272 bytes without an OOM kill. The precise native exit cause is
unresolved. The tiling case passed alone unchanged in 8.74 s.
The complete single-process regression finished with 2,866 passed, 9 skipped
and zero failures in 2,723.45 s, using
`python -m pytest tests -q -n 0 -v --durations=15`. It covered every collected
case again, including both RTX cases and all new physical checks. No timeouts,
assertions or skips were weakened. Parallel RTX stability remains a separate
unresolved limitation; the sequential pass does not establish its cause or fix it.
The serial run's observed peak GPU usage was 8,112 MiB.

Fresh evaluations passed 20/20 seeded trials each for push, button, peg and
drawer (1043-1062), and 3/3 thread cycles (1043-1045). The separate 180 s
table batch failed all five complete-table trials (7-11), each ending at one
attached leg. Its first attachment times were 131.6-132.2 simulation seconds.
No failure seed was dropped. The README records the per-task simulation durations.

The recording review recomputed thread rotation from the relative body
quaternions and axial motion by projecting displacement onto the recorded table
axis, independently of the latched progress fields. The three forward advances
were 2.2421, 2.2433 and 2.2507 mm for about 7.01 rad, with lead residuals
0.0112-0.0198 mm. All 30 samples in each released 1 s window had zero finger and
palm contact. Peg samples below the socket rim remained inside the conservative
wall bound. Table review checked four distinct persistent attachment flags,
first-attached relative poses and final seating conditions.

Eight delivered H.264 MP4s comprise a 95.667 s explicitly excerpted overview
and seven full, original-speed recordings. Every output is 2048 x 1536 at 30 fps;
the full table film contains 20,401 frames (680.033 s). Complete decoding
checked every frame count and local copies matched remote SHA-256 digests.
Browser checks played and sought all eight files, verified native dimensions
and durations, and checked the 1440 px desktop and 390 px mobile layout.
Only the thread full film uses evaluation seed 1043; the other full films show
seed 7. Evaluation counts are reported separately from those selected recordings.

## Main integration and default factory scene

The imported Apiecehann history is integrated with main while retaining main's
tactile implementation, pad frame timing and replay view filtering. Shared
dependency, recording and replay changes were reconciled explicitly. The CLI
loads the factory scene with a wood PBR table when neither a task ID nor a task
configuration is supplied; an explicit task ID keeps its original configuration.

The complete serial regression, `python -m pytest tests -q -n 0`, passed
2,926 tests with seven skips and no failures or errors in 3,013.25 s. Validation
used Linux, Python 3.12.14, Newton 1.6.0, Warp 1.18.0, PyTorch 2.14.1+cu130 and
OVRTX 0.3.0.312915 on an RTX 4090. Skips cover the unavailable Taccel mesh source,
the optional Clatter CLI, four Isaac Sim application cases and an inapplicable
orthographic angular-bound case. The upstream tactile colour weights were
available, and their tests ran.

The initial parallel attempt exposed missing worktree asset links and a stale
test assumption about the default camera configuration, and stalled in native
RTX tiling. The asset layout and test selection were corrected; the 77 related
cases then passed serially, including RTX tiling, before the complete serial
run above. Parallel RTX stability remains an unresolved limitation. No test
assertion, timeout or success condition was relaxed.

A fresh `tools/run_task.py` invocation without either task selector completed
one default factory-scene trial at seed 7: 254 control steps, one success and
508 recorded frames across wrist and scene views. The recording has 254 rows
at 30 Hz. This is a startup and recording check, not a multi-seed success rate.
