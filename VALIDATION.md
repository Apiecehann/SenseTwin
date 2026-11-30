# Validation Log & Phase-One Benchmarks

This document preserves detailed diagnostic measurements, phase-one multimodal baseline runs, camera/lens verification notes, and physical interaction task notes from earlier milestones.
For quickstart installation, architecture overview, and Lab-Real2Sim multimodal usage, see [`README.md`](README.md).

## Camera and Scripted-Control Checks

The plain-table Warp task sheet declares wrist and scene cameras. Check their RGB/depth output
and mount geometry with:

```bash
uv run python tools/diag_camera.py --task-config examples/configs/move-cup.yml --views wrist,scene --envs 1 --controller zero --steps 30 --every 1 --fps 30 --stills 2 --video --depth-video --cost-steps 0 --seed 7
```

This produces camera measurements, still images, and RGB/depth videos under
`runs/`. Both 480 x 270 views passed on the Linux environment above. The
default task sheet uses procedural cubes; downloading the cup assets does not
select their geometry.

Run one scripted grasp with the same task sheet:

```bash
uv run python tools/run_task.py --task-config examples/configs/move-cup.yml --mode eval --controller scripted --num-envs 1 --episodes 1 --seed 7 --video --deps check
```

The run prints its output directory. Pass that directory to
`uv run python tools/video_from_recording.py <run-directory>` to produce the
wrist, scene, and combined videos. Replace `<run-directory>` with the directory
printed by the run.

The Linux seed-7 check completed successfully in 254 control steps. Readback
found 254 aligned rows, 23 finite numeric channels, and 254 RGB frames per view;
the derived videos decoded successfully. This verifies one scripted cube-proxy
episode, not a grasp success rate across layouts or a learned policy.

Both task families take success thresholds from the top-level `success_*` settings
and `episode.success_hold_s`. The default hold is 1.0 second (30 consecutive control
steps at 30 Hz); runtime termination and recorded task specifications use the same
settings. Non-integral durations round up to the next control step. See the
[task contract](docs/02-tasks/contract.md#33-success-evaluation-and-the-metric-channel)
for the success criteria.

Verify that changed settings reach the task record and the GPU success latch with:

```bash
uv run python -m pytest tests/tasks/test_success_config.py tests/tasks/test_success_config_kernels.py -q -n 0
```

All 34 cases passed on the Linux environment above, including both task families,
duration boundaries, speed thresholds, and CUDA graph replay.

Separate integration tests cover camera tracking, USD cup meshes, vase
textures, gripper commands, contact readings and table collisions:

```bash
uv run python -m pytest tests/integration/test_camera_render.py tests/integration/test_appearance_mesh_cup.py tests/integration/test_vase_render.py tests/integration/test_move_cup_runs.py tests/tasks/test_gripper_action.py -q -n 0
```

All 26 tests passed on this Linux environment. These rendering checks use
`newton_warp`.

An isolated Linux environment with OVRTX 0.3.0.312915 also passed the real replay
regression in `tests/integration/test_ovrtx_replay.py`. It writes different joint
poses without stepping physics and compares images with transform invalidation
enabled and deliberately disabled. With the fix, the first moved-pose image changed;
the disabled control stayed frozen. This checks replay synchronization on one GPU,
not all RTX features or pixel-identical output across frames. The expanded workbench regression now includes this OVRTX test.
See [replay validation](docs/11-recording/replay.md).

The dependency regression command is:

```bash
uv run python -m pytest tests/deps -q -n 0
```

The dependency tests contributed 430 passes to the complete Linux regression,
with five optional `ovrtx` modules skipped during collection. Repeating the
installation required no package changes. The dependency check retains the
Warp and USD compatibility warnings described above.

Run the complete suite after active simulation and replay jobs have finished;
paused jobs still retain GPU contexts and memory needed by the RTX tests.

```bash
uv run python -m pytest tests -q
```

The historical pre-phase-one Linux run with Warp and OVRTX completed with **2,717 passed,
9 skipped, zero failures** in about 25 minutes. This includes four robot
composition checks, model conversion, contact regressions and RTX replay.
The phase-one baseline regression completed with **2,835 passed,
9 skipped, zero failures** in 1,772.96 s. It includes three
repetitions of the unchanged bulb return assertions, the Robotiq table-grip
regression, dependency command/profile checks and presentation tests.
The physical-task revision completed its full single-process regression with
**2,866 passed, 9 skipped, zero failures** in 2,723.45 s using
`uv run python -m pytest tests -q -n 0`. Both RTX cases that had failed in
parallel attempts passed in this complete run. Two-worker RTX stability remains
unresolved; the serial result does not certify concurrent execution.
The test runner supplies small default CPU thread pools; no extra shell
variables are needed. Skips cover unavailable Taccel assets/weights, the
Isaac Sim application backend and an inapplicable orthographic-lens case.
Complete workbench task rollouts are reviewed separately below.
See [development notes](DEVELOPMENT.md) for change attribution.

## Collection, Training, and Evaluation

The Linux review used four environments with fixed seeds 1000 through 1003:

| Path | Observed result |
| --- | --- |
| MoveCup with the default cube proxy | 4/4 successful episodes, 367 control steps each |
| CubePlate with the shared camera/contact sensor declarations | 4/4 successful episodes, 268 steps each |
| Joint/absolute HDF5 export | 4 episodes, 1,468 rows; 42 state columns and 8 action columns |
| Short state-only ACT and DP training on CPU | Each completed 35 optimizer steps with finite training/validation losses and reloadable checkpoints |
| Checkpoint-driven evaluation on GPU | Each ran one full 660-step episode without a runtime error; neither completed the task |

For a small collection using the shipped task and export sheets:

```bash
uv run python tools/run_task.py --task-config examples/configs/move-cup.yml --mode collect --controller scripted --num-envs 4 --episodes 4 --seed 1000 --video --video-env all --export hdf5 --export-config examples/configs/export.yml --no-export-successful-only --deps check
```

Readback matched all state/action rows and all 2,936 camera frames to the source
recording. Joint actions are target angles in radians; the gripper column is a
normalized command. Episode boundaries and padding were checked. The training
split used three episodes and held out one; normalization used only the training
episodes. Training used small models for one epoch, without visual inputs.
These checks establish the data and execution path, not a learned success rate.
The MoveCup batch used its default left-side instruction; other side settings
and broad layout coverage still need evaluation.

For the reference USD cups, use the side-grasp example after fetching the assets:

```bash
uv run python tools/run_task.py --task-config examples/configs/move-cup-usd-side.yml --mode eval --controller scripted --num-envs 1 --episodes 1 --seed 7 --video --deps check
```

This configuration completed one seed-7 episode successfully in 372 control steps.
It is an explicit alternative task configuration, not a change to the default cube
example. One successful seed does not establish a general cup success rate.

Simply changing the default sheet to `cup_spawn_mode: usd` retains a top grasp.
That seed-7 run timed out at 660 steps without lifting the cup: the weaker finger's
peak spring load was about 2.04 N, below the 2.30 N grasp gate. Contact inspection
found load on the finger's sloping face near the lower rim; the nominal rim-radius
width does not account for that geometry. Side grasping contacts the flat finger
face and derives a different wall-limited press/load gate. No gate was manually
relaxed, but these two approaches must not be described as an identical-threshold
comparison. Top-grasp calibration remains unresolved.

After the smoke run passes, explore the configuration examples in this order:

| Step | Example |
| --- | --- |
| Collect task trajectories | [HDF5 collection](examples/collect-hdf5/) |
| Collect camera observations | [Camera collection](examples/collect-cameras/) |
| Train ACT | [ACT configuration and entry point](examples/train-act/) |
| Train Diffusion Policy | [DP configuration and entry point](examples/train-dp/) |
| Evaluate ACT | [Evaluation example](examples/evaluate-act/) |

Replace dataset and checkpoint paths in the training and evaluation examples
with the outputs from your own runs. Model inputs are determined by
configuration; check the observation settings to confirm whether visual input
is enabled.


## Phase-One Multimodal Path

The phase-one path uses Franka + Panda Hand, Newton Warp, joint/absolute actions
and HDF5. It retains camera acquisition, availability and decision times, camera
poses, metric units and explicit validity masks. Reused 10 Hz camera frames keep
their original timestamp while control runs at 30 Hz. Required missing modalities
raise an error. Force means two named body contact resultants (three components in newtons
each), plus validity; it is not a wrist force/torque sensor.

| Check | Observed result |
| --- | --- |
| Fresh uv environment, cached downloads/source | Dependency check and headless episode passed; RGBD+force scripted rollout also succeeded in 261 steps / 8.7 s simulation / 23.0 s loop wall |
| Plane, box and moving-camera geometry | Maximum tested error below 0.000001 m, against a predeclared 0.002 m limit |
| 1 kg static load, X/Z directions, release/reset | 9.81 N reference; error below 0.000001 N, against a predeclared 3% limit |
| Scripted CubePlate collection, seeds 100–109 | 10/10 success, 2,583 rows with RGBD, point clouds and force |
| Restored ACT: state / RGB / RGB+depth+points | After 5,005 updates: 0/5, 1/5 and 0/5 on seeds 200–204; 22 s episode limit |
| Other three robot/gripper profiles | Each loaded, moved and recorded 90 steps / 3 s with the declared sensors; full tasks were not rerun |

ACT variants share the same 8-training/2-validation episode split, seed 42,
24-channel policy+force vector, ACT core dimensions and optimization settings.
Visual/metric encoders add parameters, so total model sizes differ. The state
control omits images but still reads force. All three initial 520-update pilots
scored 0/5, with less than 6 mm maximum cube lift. A fixed follow-up trained each
variant for 5,005 updates and retained all five evaluation seeds, including failures:

| Input | Best validation loss | Joint MAE (rad) | Gripper command MAE | Success |
| --- | ---: | ---: | ---: | ---: |
| state + force | 0.14191 | 0.01557 | 0.09596 | 0/5 |
| RGB + state + force | 0.18508 | 0.02489 | 0.10532 | 1/5 |
| RGB + depth + points + state + force | 0.20479 | 0.02723 | 0.11162 | 0/5 |

The RGB success was seed 201, at 9.233 s simulation. The other 14 trials timed
out at 22 s; failed RGB and multimodal trials did not achieve a sustained lift.
Checkpoints were selected using validation loss only. These are exploratory
small-data results on previously inspected evaluation seeds, with one training
seed; they do not establish a modality advantage or generalization performance.

Collect the multimodal demonstration set:

```bash
uv run python tools/run_task.py --task-config examples/configs/cube-plate-rgbd.yml --mode collect --controller scripted --num-envs 1 --episodes 10 --max-steps 10000 --seed 100 --export hdf5 --export-config examples/configs/export.yml --no-export-successful-only --run-root runs/phase-one --tag train-data --deps check
```

Use the printed HDF5 directory as `--dataset` in
[the ACT example](examples/train-multimodal/run.sh).
Choose [state](examples/train-multimodal/state.yml),
[RGB](examples/train-multimodal/rgb.yml), or
[RGB+depth+points](examples/train-multimodal/model.yml).
Restore the resulting checkpoint with the same task configuration and
`tools/run_task.py --checkpoint <checkpoint> --mode eval --episodes 5 --seed 200`.
The tool's full example is [the evaluation entry point](examples/evaluate-act/run.sh);
use `--max-steps 3300` for these five 22 s episodes.

Inspect an exported episode without running physics:

```bash
uv run python tools/inspect_multimodal.py <dataset.h5> --output runs/phase-one/observations --episode 0 --source scene --row 130 --depth-max-m 4
```

This writes labelled RGB/depth/force plots, a world-coordinate visible-point PLY,
force CSV, and a 1× video. [Sensor contracts](docs/04-hardware/pointcloud.md),
[metric encoders](docs/09-policy/sensors.md) and
robot compatibility examples for [Franka/Robotiq](examples/robot-modalities/run.sh),
[Flexiv/Panda](examples/robot-modalities-flexiv-panda/run.sh), and
[Flexiv/Robotiq](examples/robot-modalities-flexiv-robotiq/run.sh) describe the boundaries.

### Tabletop assets

The [tabletop manifest](assets/sources/tabletop.json) pins six Poly Haven models
and eight ambientCG 2K PBR material sets, with source/license URLs and hashes.
Fetch its named sets with `python -m assets fetch`, then run
[the three-seed preview](examples/preview-tabletop/run.sh).
The manifest's set names all begin with `tabletop_`.
Same-seed previews reproduce exactly; appearance changes preserve depth geometry.
Warp currently uses diffuse textures and does not validate full PBR normal,
roughness or metallic shading. Props use conservative static box colliders.

[The tabletop task sheet](examples/configs/cube-plate-tabletop.yml) passed one
261-step scripted CubePlate episode (8.7 s simulation, 28.7 s loop wall,
44.8 s including scene setup and recording finalization).
This checks scene integration; it is not a policy result.

### Contact audio and table efficiency

The platform also provides [rigid modal audio](examples/audio_validate/run.sh) and
[water bubble audio](examples/audio-liquid/run.sh). These run inside this checkout
and use its Python environment. Install the optional pinned source assets and
compile the CPU water-sound renderer:

```bash
uv run python tools/audio_assets.py --build
uv run python tools/audio_validate.py --scenario rigid --output runs/audio
uv run python tools/audio_validate.py --scenario liquid --stage smoke --output runs/audio
uv run python tools/audio_validate.py --scenario liquid --stage full --output runs/audio
uv run python tools/pour_audio.py --output runs/audio/pouring
```

FluidSound compilation needs system CMake, a C++11 compiler and Eigen 3.4.
The installer can reuse an existing verified source directory with
`--cache-root <directory-containing-ObjectFolder-and-FluidSound>`.
The rigid scenario uses Newton SolverMuJoCo contacts and the pinned ObjectFolder
audio model; the water scenario uses the official GlassPour bubble trajectory.
Both write WAV, raw numerical signals and machine-readable checks. The reusable
modal renderer supports sample-accurate events, persistent ringing and independent
environment reset. [Online pouring](examples/pour_audio/run.sh) adds a stepwise
Newton MPM environment: prescribed cup angle, moving liquid particles, arrival
energy and a causal audio block. Its upright/pour/tilt-back controls write an
offline `index.html` player alongside raw particles, actions and waveforms.
The online bubble bank approximates unresolved entrainment; it is not FluidSound's
coupled solver. Water-like MPM, free-surface height and sound quality are not
calibrated to real pours. The environment can be imported as `PourAudioEnv` from
`tasks.pour_audio.env`; it is a physics/audio experiment, not an IsaacLab robot
task ID or a microphone observation in every policy. See [the pouring contract](docs/02-tasks/pour-audio.md)
and [the audio contract](docs/04-hardware/audio.md).

After online pouring, [compare its approximate bubble events](examples/audio-from-pour/run.sh)
with both official FluidSound integration schemes:

```bash
uv run python tools/audio_validate.py --scenario liquid --bubble-file runs/audio/pouring/pour/approximate_bubbles.txt --output runs/audio/pour-reference
```

[The audio example](examples/contact-audio/run.sh) drives a real Newton cube/plane
contact sequence and produces WAV, MP4 and timestamped events. Install the .NET 8
SDK, then run [the pinned Core build](examples/contact-audio/build.sh).
The Python environment does not install .NET or Clatter automatically.
The adapter calls Clatter's seeded public API and applies an explicit closing-speed
excitation gain. This is an uncalibrated offline prototype; online latency and
policy audio inputs are unverified. Clatter has the Hippocratic License 3.0,
separate from the CC0 visual assets. See [the audio contract](docs/04-hardware/audio.md).

The new [180 s IKEA evaluation](examples/configs/ikea-table-180.yml) keeps the task's
physical and success conditions. At seed 7, the baseline assembled 0/4 legs in
180 s; the measured-grip optimization assembled 1/4, first attached at 153.97 s.
Both full tasks timed out. Regrip time for leg 0 fell from 67.73 s to 36.37 s.
Loop wall times were 687.3 s and 701.0 s respectively (699.5 s and 713.2 s
from run creation through finalization). The current contact correction was
rechecked with the retained Panda trajectory: 1/4 legs, first attachment at
153.43 s and loop wall time 691.09 s. No wall-speed improvement is claimed. The historical 16-minute demonstration was 974.07 s of simulation,
with 14,867.9 s wall time. Timing and phase counts are written to `timing.json`.

The version-constrained installation was verified from an independent source
export in new Python 3.12.14 simulation and converter environments. A 261-step
scripted RGBD/force episode succeeded, and native overview/closeup videos decoded
completely. Declared source/asset and package caches were reused; see
[the reproduction profile](docs/01-dependencies/reproduction.md) for scope.
The profile is not a universal `uv.lock` or wheel-content hash lock.
For changes, verification scope and remaining work, see [DEVELOPMENT.md](DEVELOPMENT.md).

### Native presentation and comparison

Render the original recorded poses into full-resolution videos with a second,
closer camera, fixed lighting and real shadow rays:

```bash
uv run python tools/replay_render.py --recording <recorded-run> --task-config examples/configs/cube-plate-rgbd.yml --presentation-out runs/presentation/rgb --presentation-config examples/replay_render/presentation.yml --render-long-edge 2048 --crf 16 --warmup-frames 2
```

Use the task/sensor configuration that produced the recording. The output directory
must be empty. Open its `gallery.html` to play both views together, seek, step frames
or filter trials. Original model observations and success flags are preserved.
The extra camera is for presentation; changing a checkpoint's input resolution
requires a separate data/model experiment.

For a scripted reference collected with the same configuration and seeds, render
a second gallery and run `bash examples/compare_galleries/run.sh` after setting
its paths. The comparison labels each trajectory's outcome and duration separately.
It follows simulation time at 1x and holds the shorter trajectory's last frame.

## Workbench Task Development

These tasks adapt the pinned [EmbodiedSWE](https://github.com/EmbodiedSWE/EmbodiedSWE)
assets and mechanics to robot arms. [OpenTacBench](https://github.com/Apiecehann/OpenTacBench)
provides the robot-composition reference. Source attribution, revisions and
checksums are in [asset provenance](docs/03-assets.md#7-workbench-reference-assets).

Fetch the optional workbench assets after the base installation:

```bash
uv run python -m assets fetch embodied_robots embodied_bulb embodied_table embodied_eggs embodied_fruit embodied_room workbench_materials menagerie_robotiq
uv run python -m assets verify embodied_robots embodied_bulb embodied_table embodied_eggs embodied_fruit embodied_room workbench_materials menagerie_robotiq --digest
uv run python tools/deps.py --renderers ovrtx
```

| Task | Configuration | Controller | Collection step budget | Video review |
| --- | --- | --- | --- | --- |
| Bulb screwing | [bulb.yml](examples/configs/bulb.yml) | `bulb_scripted` | 14400 | Franka/Panda full video passed |
| IKEA-style four-leg table | [ikea-table.yml](examples/configs/ikea-table.yml) | `ikea_scripted` | 36000 | Franka/Panda full video passed |
| Three eggs and carton lid | [egg-carton.yml](examples/configs/egg-carton.yml) | `eggs_scripted` | 2700 | All four profiles have verified full videos |
| Banana slicing | [slice-fruit.yml](examples/configs/slice-fruit.yml) | `fruit_scripted` | 9000 | Franka/Panda full video passed |

Use the table's step budget for `--max-steps`. For example, collect an
egg-packing episode without rendering during physics:

```bash
uv run python tools/run_task.py --task-config examples/configs/egg-carton.yml --mode collect --controller eggs_scripted --num-envs 1 --episodes 1 --max-steps 2700 --seed 7 --physics-preset precise --no-camera --run-root runs/workbench
```

Use the output directory printed by collection for replay, then the replay's
output directory for video export:

```bash
uv run python tools/replay_render.py --recording <collection-directory> --task-config examples/configs/egg-carton.yml --out runs/workbench-render
uv run python tools/video_from_recording.py <replay-directory> --out runs/workbench-videos/eggs --no-panel
```

The angle-bracket arguments are the directories from your own run. Replay warms
the renderer before recording frames, then reproduces the measured trajectory
without advancing physics. Check the collection's success count; video creation
alone does not establish task success.
Replay uses the collection-time configuration. If defaults changed since
collection, state those original values explicitly in the replay sheet; task
identity checks reject incompatible settings.

Each sheet defaults to `robot: franka_panda`. To use another combination,
change the sheet's `robot` field and use that same sheet for collection and replay:

| Robot profile | Arm | Gripper |
| --- | --- | --- |
| `franka_panda` | Franka | Panda Hand |
| `flexiv_panda` | Flexiv Rizon 4 | Panda Hand |
| `franka_robotiq` | Franka | Robotiq 2F-85 |
| `flexiv_robotiq` | Flexiv Rizon 4 | Robotiq 2F-85 |

All four combinations passed physical cube grasp, lift, placement and release
checks, including recorded-joint replay. Historical complete workbench coverage is:

| Robot profile | Bulb | Four-leg table | Eggs and lid | Seven cuts |
| --- | --- | --- | --- | --- |
| Franka + Panda Hand | Passed | Passed | Passed | Passed |
| Franka + Robotiq 2F-85 | Passed | Under review | Passed | Passed |
| Flexiv + Panda Hand | Passed | Passed | Passed | Passed |
| Flexiv + Robotiq 2F-85 | Pending | Passed | Passed | Passed |

Each pass is one complete seed-7 episode plus independent recorded-state
checks against the original final-state bounds. It establishes that execution,
not a success rate across layouts. These entries include earlier controller revisions.
The physical-task revision below rechecks a complete table only on Franka/Panda;
its targeted regressions do not replace full runs on the other profiles.
Video coverage is listed separately above.

The `factory` scenery preserves physics geometry and requires OVRTX. Its
appearance seed controls the wood texture, UV placement, tint and lighting.
Slicing uses presegmented rigid fruit: a measured knife contact releases each
connection. Table legs lock only after measured thread rotation and seating.
See [task mechanics and acceptance](docs/02-tasks/workbench.md).

## Physical Interaction Tasks

The physical references use Franka/Panda and privileged object measurements.
They are scripted controllers, not trained policies. The task contracts distinguish
contact motion, passive joints and IKEA's measured-seat-triggered fixed connection.

| Task | Configuration | Controller | One-episode step limit |
| --- | --- | --- | --- |
| Friction push and stop | [push-block.yml](examples/configs/push-block.yml) | `push_scripted` | 750 |
| Passive spring button | [spring-button.yml](examples/configs/spring-button.yml) | `button_scripted` | 600 |
| Round peg insertion | [peg-insert.yml](examples/configs/peg-insert.yml) | `peg_scripted` | 1350 |
| Thread advance, retention and removal | [thread-cycle.yml](examples/configs/thread-cycle.yml) | `thread_scripted` | 7200 |
| Passive drawer opening and closing | [drawer-cycle.yml](examples/configs/drawer-cycle.yml) | `drawer_scripted` | 900 |
| Full IKEA assembly | [ikea-physical.yml](examples/configs/ikea-physical.yml) | `ikea_scripted` | 36000 |
| Separate 180 s IKEA challenge | [ikea-physical-180.yml](examples/configs/ikea-physical-180.yml) | `ikea_scripted` | 5400 |

Push, button, peg and drawer use repository-owned geometry. Threading and IKEA
require the original `embodied_table` assets fetched above. The thread cycle has
no seating weld; it checks actual relative rotation, axial lead, released retention
and reverse removal. It does not establish tightening torque or preload.
The evaluated references cover seeded nominal layouts plus selected independent
mechanism fixtures. Paired open-loop/feedback comparisons, keyed or square pegs,
broad material randomization and full trials on other robot profiles remain
future work. These references do not establish calibrated force-control performance.
Mechanism dimensions, approximations and acceptance are in
[the physical task contract](docs/02-tasks/physical.md).

The completed reference evaluations use the configurations above with one live
environment. Durations are recorded step counts divided by the 30 Hz action rate,
not render or experiment wall time. Reproduce the counts with
`tools/run_task.py --mode eval`, the stated controller and the recorded seed range;
inspect its trial summary and recording episode metadata. Set `--seed` to the
first seed, `--episodes` to the trial count, and the run-level `--max-steps` to
at least the one-episode limit times that count; each trial retains the task's
configured episode limit. Use `--no-camera --no-video` for state-only collection,
then render the retained trajectories separately.

| Reference | Evaluated seeds | Complete successes | Mean simulated duration |
| --- | --- | --- | --- |
| Push | 1043-1062 | 20/20 | 12.738 s |
| Button | 1043-1062 | 20/20 | 9.930 s |
| Peg | 1043-1062 | 20/20 | 19.080 s |
| Drawer | 1043-1062 | 20/20 | 21.165 s |
| Thread cycle | 1043-1045 | 3/3 | 91.533 s |
| Full IKEA | 7 | 1/1, four distinct legs | 680.033 s |
| 180 s IKEA challenge | 7-11 | 0/5, one leg each | 180.000 s |

The paired seed-7 table baseline took 794.700 simulated seconds; the changed
unloaded return and regrip reduced that to 680.033 s (14.43%). This single pair
does not establish a population-wide speedup. The three thread cases are small
engineering checks, not a broad robustness estimate. The 180 s target remains unmet.

Independent checks in `tests/integration/test_physical_mechanisms.py` cover
loaded mass and frictional stopping, the passive spring force law and return,
the hollow socket's floor and wall, released thread support and passive drawer
decay. `tests/tasks/test_physical_acceptance.py` checks rejected incomplete states.
Recordings additionally permit independent quaternion-relative rotation and
table-axis displacement checks; the three thread engagement lead residuals were
0.0112, 0.0116 and 0.0198 mm in the model, with zero recorded finger and palm
contact during each full 1 s retention window. These are simulator diagnostics,
not real-world measurement precision.

For a button cycle and a native 2048-pixel replay:

```bash
uv run python tools/run_task.py --task-config examples/configs/spring-button.yml --mode eval --controller button_scripted --num-envs 1 --episodes 1 --max-steps 600 --seed 7 --no-camera --run-root runs/physical-tasks
uv run python tools/replay_render.py --recording <run-directory> --task-config examples/configs/spring-button.yml --presentation-out runs/physical-tasks/presentation/button --presentation-config examples/replay_render/physical-button.yml --render-long-edge 2048 --crf 14
```

Replace `<run-directory>` with the directory printed by the first command;
presentation requires an empty output directory. The stored trajectory is replayed
without physics stepping. Both overview and close-up are rendered at native
resolution; model observation resolution remains separate.

[The annotation example](examples/physical_video/run.sh) adds a synchronized
overview, measured curves, moving time cursor and recorded outcome to a close-up.
Set its paths to the files produced above. It retains every frame at the original
simulation rate and verifies the encoded frame count.

## Current Limitations

- Two-worker full regressions encountered an existing RTX replay timeout and,
  in another run, an RTX tiling worker exit followed by a stalled test scheduler.
  Each RTX case passed alone unchanged; the complete serial suite passed.
  Concurrent RTX stability is still unverified. See the development notes.
- Flexiv/Robotiq bulb assembly exhausted the former 400-second budget during
  a regrip, just above the original seat-depth boundary. The shared budget is
  now 480 seconds; its complete rerun remains under review.
- Table assembly checks stud clearance, shaft alignment and settling before
  turning. Historical full passes on other profiles predate the latest unloaded
  return/regrip timing. Only Franka/Panda has a complete rollout of this timing
  revision; broader profile coverage requires new full runs.
  See the development notes for the measured scope and remaining limits.
- Workbench acceptance currently covers individual seed-7 episodes. An earlier
  Flexiv/Panda slicing run produced a non-finite live Jacobian. State replay and
  FK stress checks did not reproduce it; both a diagnostic rollout and the
  ordinary production rerun passed. The original cause remains unisolated.
- The installer has been checked with an empty Linux Python environment. Its USD
  provider split and Warp override remain explicit upstream metadata exceptions;
  the revised installer has not been revalidated on Windows.
- The USD cup's top grasp currently fails. Side grasping passed one seed, and
  cube/plate results cover only the small fixed-seed batches above; broader layouts
  and both placement directions remain to be evaluated.
- Joint/absolute HDF5 and short ACT/DP execution were checked. Phase-one ACT
  pilots now include RGB and RGB+depth+point-cloud inputs. After 5,005 updates,
  state/RGB/multimodal scored 0/5, 1/5 and 0/5; robust learned grasping remains
  unverified. Multimodal exports to LeRobot/Zarr remain outside the verified path.
- Full-project regression covers Warp and the installed OVRTX backend, including
  replay synchronization and seeded appearance in mixed Warp/OVRTX scenes.
  Other GPUs, the Isaac Sim application backend and Taccel paths requiring
  external assets/weights remain unverified.
- Older recordings declared a 0.5-second success hold while executing 1.0 second.
  Correcting the recorded default changes the task spec hash. Existing recordings
  and checkpoints retain their original metadata and must not be treated as a
  matching task specification solely because the task ID is unchanged.
- A locked environment based on `uv.lock` is not yet provided.
- Supported image types and appearance capabilities differ across rendering
  backends.
- Action representations supported by data export are not all supported by
  training and closed-loop evaluation.

See [hardware and sensors](docs/04-hardware/README.md),
[policy learning](docs/09-policy/README.md), and
[data export](docs/10-export/README.md) for details.
