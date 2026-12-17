# Twin26 experiment code

Start at [the experiment CLI](../../scripts/twin26.py). Run the following commands from the checkout. The first two use only the Python standard library.

```powershell
python scripts/twin26.py list-tasks
python scripts/twin26.py list-policies
python scripts/twin26.py doctor
python scripts/twin26.py plan --suite configs/twin26/track_tactile.json
```

`list-tasks --json` shows the current ID, version, embodiment and acceptance scope for every task. Each short code selects one version. The CLI rejects obsolete full IDs.

## Official experiments

Training, evaluation and the five supplied suites default to `official`. Check a method on the machine that will run it.

```powershell
python scripts/twin26.py audit-models --policy act --policy dp_unet --policy fastwam --strict
python scripts/twin26.py audit-models
```

The first command returns a nonzero status if any selected implementation is blocked. The second lists the evidence and missing requirements for every policy. `doctor --strict-sources` checks checkout availability only. `plan` lists missing registrations without launching jobs. `run` stops before dispatch when a suite contains a blocked method.

The [source lock](../../configs/twin26/sources.lock.json) distinguishes source inventory, released files and reviewed execution recipes. The current in-process policies, including local ACT, DP, DP3 and EventMemory, are debug implementations. All external adapters still need reviewed recipes. Do not start a formal run with a replacement backbone, a generic ImageNet checkpoint, a scratch initialization or a custom launch command.

### Registering an upstream method

1. Check the author's published repository and release. Record the upstream URL and full Git commit in `repositories`. Check out a clean copy in `third_party` or the configured `SENSETWIN_THIRD_PARTY` directory.
2. Pin the official model ID, immutable revision, filename and SHA-256 in `official_releases[policy_id]`. Set `SENSETWIN_OFFICIAL_WEIGHTS_<POLICY_ID>` to the downloaded file and configure the dedicated Python interpreter shown by `audit-models`. The two FastWAM locks refer to the [released LIBERO base and Optional IDM checkpoints](https://huggingface.co/yuanty/fastwam/tree/8eaceeb24c3cc92ff2a9c9a9d266a4941b836705). They do not establish compatibility with the Twin26 joint action space.
3. Review the unmodified training entrypoint, actual load of those weights, data conversion, model class and output tensor counts. Record a policy-specific `official_recipes` entry only after this check. `entrypoint` and `model_file` must be tracked upstream paths. `args` is a list of arguments that consumes `{official_weights}`, `{export_manifest}` and `{output_checkpoint_dir}`. `model_class` is the qualified Python class name. `checkpoint_numel` and `inference_params` map supported action dimensions (`"8"`, `"14"`) to the total stored tensor elements and deployed model parameter counts respectively. Leave unsupported policies unregistered.
4. The evaluation worker checks the model class, source file and parameter count against that recipe. Supply `official_policy_id`, `action_dim`, and the loaded checkpoint bundle digest to the server. A bound handler can expose its upstream model through `official_model`. Keep the provenance in checkpoints and test reports. A changed source lock invalidates the prior registration for export.

The [checks](../../sensetwin/learning/twin26/official.py) guard against accidental substitutions. They depend on reviewed recipes and trusted training and evaluation hosts. The example below exercises a debug port. Historical reports and debug runs can be inspected with `export-tables --include-smoke` and cannot enter the default summary.

## Tasks and collection

**D01–D08 use [RGB-D and fused point clouds](twin26-geometry.md).** The current D-series pilots retain robot states, actions, timestamps and calibration. Physics contacts remain available to the controller and scorer. D-series previews have no audio stream. In mixed suites, D tasks exclude policies that depend on touch or sound and skip sensor interventions. Use a new pilot directory for this profile. Earlier D-series multisensor pilots remain available for inspection.

[The task catalog](../../configs/twin26/tasks_twin26.json) defines 16 single-arm and 10 dual-arm tasks. [The input lock](../../configs/twin26/task_files.lock.json) lists the required source files, assets and SHA-256 digests. Some current programs import shared files from earlier team deliveries. These files are dependencies of the selected task. Only that task is registered.

### Run on tx8

```bash
source /home/tione/notebook/tx8/sim/activate.sh
python -B scripts/bench.py --list
python -B scripts/bench.py audit
python -B scripts/bench.py run A04 --case 0 --out-dir "$(mktemp -d)/expert"
python -B scripts/bench.py run O04 --out-dir "$(mktemp -d)/playback"

# One design case. The D01 expert must finish both target orders.
out=$(mktemp -d "$S/pilot-XXXXXX")
python -B scripts/bench.py collect D01 --case 0 --out-dir "$out"
python -B scripts/inspect_twin26.py "$out" --output "$out/review" --deep
```

`run` preserves the original format and returns 1 for a negative expert verdict. `collect` runs one current case and returns 0 only after the entire group has passed expert scoring, sensor checks, HDF5 readback, dataset loading and preview generation. Exit 2 covers incomplete groups, restricted modes, local jaw fixtures, partial kinematic observations, the local tool and the water process. The stage `fixture_readback` means the native commands are readable with `FixtureDataset`. A jaw fixture has no joint-space demonstration. Read `progress/<code>.json` for case zero and `progress/<code>-<case>.json` otherwise. `raw/` contains the original evidence. The launcher refuses to overwrite an attempt. Append `--resume` to the same collection command to inspect existing results, verify the raw and shard hashes, and finish missing packaging steps. A failed or interrupted expert stays in place. Use a new output directory to retry that expert.

The Linux pilot uses 224-square calibrated RGB and axial Z at 30 Hz, one common 55-degree scene view and one wrist camera per arm where available. A01 uses a fixed inspection camera and O01 uses a tool-relative camera. Files record the world transforms and the original depth label. The loader inspects 2,048 fused XYZ/RGB points per decision. Source pixels allow independent reconstruction. For tasks that include audio, the waveform is 48 kHz mono. Each log-Mel observation ends at the decision, before the corresponding action. The closing packet never enters that decision.

Outside the D series, optical pads use simulated normal loading with the G1/Xense or S3/NeoTe model. A03 uses the actual 40-sided tin at each solved contact pose. The independent A02 Panda pilot uses the locked 24-sided bottle wall. The A04 downward pad pilot uses the 128-sided inlay on the locked mill cap. The O01 arm pilot projects the solved GO2 housing hull onto each pad. Other G1 pilots use an assumed 100 mm pressure shoe. Source contacts and exclusions are retained. Out-of-range loads fail the shard. WorldSonus models impacts from increasing pad contact energy with assumed stiffness and materials. The model omits environmental sounds and shear. MuJoCo replay uses the solved geometry, virtual cameras and a depth-tested height field derived from the same lab surface as Newton. Both RGB and Z use the pixel centre. The D06 pilot uses the shared visual studio at the original dual-arm base locations and retains the original physical table and clearance audit. Newton uses the original studio lighting and surfaces with 8 samples per pixel and 2.5 EV. The capture backends are visually different. These are uncalibrated pilots. Only `Twin26WindowDataset(..., inspect_pilot=True)` opts into inspection. Official dispatch requires a separate train archive and the approved upstream implementation and weights. Keep test cases independent and use all training demonstrations without a validation split.

* D01, D02, D03, D04 and D06 run the original 30 Hz camera and physics programs. Run these serially on tx8. D01, D03 and D04 require both targets of the matched layout. D05, D07 and D08 save physical state trajectories.
* T01 requires exact reproduction of the pickup trajectory. The native Linux software stack on tx8 fails the bitwise pickup check. Case 0 passes the original assertion in a Windows guest on tx8 using Wine and QEMU. The simulator, pickup and task verdict run there before comparison with a separate Windows run. The environment variable `SENSETWIN_T01_RUNTIME` selects the pinned guest. Clear it explicitly to use native Linux. Run `python -B scripts/prepare_t01_runtime.py "$S/t01-runtime"` to verify the installation. The separate host snapshot contains dependencies only. For a fresh path, pass `--restore "$S/t01-runtime-linux-x64-v1.tar.gz"`. T02 through T08 use the task-specific contact and motion records.
* A01 through A05 retain the audio engine's build, case ID and outcome. A01 replays the water jet and checks every listener packet, falling volume and stop decision. Its `process_readback` stage uses `FlowDataset` with four process variables for inspection and two decision flags. The audio controller receives no visual or process-state input. A02 replays the bead solver, checks every 60 Hz source frame and records container loads and bottle velocity. `BeadDataset` uses the task’s rigid grasp and offline arm kinematics. No pad forces are available. A04 uses the coffee grinder. Its `MillDataset` exposes the current listener history, a reconstructed Panda pose, press displacement and total button force. The original A04 trajectory has no optical contact. Replaying the current case uses the locked mill-v2 shell and Panda geometry. A05 also supplies a verified three-camera reconstruction, native sound and two solved right-hand optical pads. The `kinematic_readback` stage uses `KinematicDataset` with 16 offline joint and finger coordinates and 13 next-tool targets. The prescribed pick has no measured finger forces. The visual mesh has a separate digest in `configs/twin26/visuals.lock.json`.
* O01 exports `tool_readback`. `ToolDataset` checks the 2 kHz solver alignment, 100 Hz measured state and action offsets, and 30 Hz causal audio. Cameras use the original millimetre geometry and a virtual tool mount. Only axial force is available.
* O03 exports the four calibration branches. O04 provides only the approved B playback and model. Use `run` for playback. Neither reports a single pass rate. Check the scope of each task before using the outputs.

The [runners](../../sensetwin/envs/sim2real_bench/current.py) preserve each expert's raw format. Native trajectory collection, a common training archive and a closed-loop policy environment are separate stages. The pilot adapter supports native D01–D04 and D06 observations, recorded-state T01 rendering, replay of D05, D07, D08 and T04–T08, and native A03, T02, T03, O02 and O05 jaw commands. Use `collect A05 --case 0 --arm-pilot piper-peg` and supply its independent directory with `--peg-arm` for review. The left gripper holds a free pick. Its measured tip crossings and the right-hand tuning shaft drive the current string and room model. String reaction forces and body collision are omitted. The optical image of one pad matches the unloaded reference during a 0.239 mN sample at step 380. For a separate O05 trial, use `collect O05 --case 0 --arm-pilot piper-cell` and pass its directory to `inspect_twin26.py --cell-arm`. Two torque-driven PiPER arms support the mouse and press the battery. The second approach follows the original force feedback. The first press already succeeds in this case. Pickup and recovery from an initial failure remain untested. Use `collect A02 --case 0 --arm-pilot panda-bead` in a separate directory to inspect a Panda and 2F85 driving the original three-axis bottle with contact. The original A02 rigid-grasp run keeps its own action space and has no optical pads. Supply the independent arm directory with `--bead-arm` during review. Both A02 wrist views use flange negative X to keep the lens above the table. Use `collect A04 --case 0 --arm-pilot panda-press` in its own directory and pass that directory to `inspect_twin26.py --press-arm`. This independent simulation remounts both optical pads facing down and couples the native spring-loaded button to each finger. The last joint coordinate is the linkage opening in metres. The mounts change the pad spacing. The original listener receives completed 48 kHz packets, with its decision checked against a recording regenerated from the measured power interval. Collect O01 independently with `collect O01 --case 0 --arm-pilot panda-driver` and pass its directory via `--driver-arm`. The arm begins with a vertically constrained GO2 in its grasp. The original controller sees measured tool movement and native sound. At 30 Hz the first arm observation is at 40 ms to allow for delivery of whole 10 ms packets. In the original local-tool diagnostic, 142 of 213 sample-indexed observations would require parts of a still-open audio packet. The original 100 Hz task loop always receives complete packets. The original A03 fixture uses the action immediately after the completed 1200 Hz step. Its offline arm positions drive the virtual wrist camera. For an independent Panda simulation, use `collect A03 --arm-pilot panda-can --case 1` with a separate output directory. Only cases 0 and 1 are supported. Pass that directory to `inspect_twin26.py --can-arm` after checking both cases. The pilot replays measured torques and slide forces, verifies the hand camera against forward kinematics and checks the original acoustic decisions against continuous PCM16. Keep the ambiguous case 0 fixture verdict. Its first classification changes with a peak difference of four PCM16 counts in the motion-driven audio. Inspect the [per-task pilot report](twin26-pilot.md) for version, source platform, verification, and remaining gaps. A successful expert can still fail sensor checks. O03 and O04 cannot qualify as demonstrations. Both backends require `assets/models/sim2real_bench/_studio_textures/lab_felt_v5_surface.npz` with SHA-256 `7f4d989fb740df5f1eef613f93e035f9eea06c8057bbf3dcf52617246a0be073`. This generated asset is installed separately on tx8 and excluded from Git. To re-render one recorded MuJoCo pilot, run `python -B scripts/reproject_twin26.py D05 --base "$original" --output "$separate"`. The operation checks the old evidence and compares native controls, state and time against the original shard. It also compares contacts, optical responses and audio where these are retained.

Review `index.html` in the exported folder for all 26 task slots, including absent records. Synchronized previews and interactive clouds at peak load or combined flow come from the same shard. D04 diagnostics use the recorded camera and contact files. Use `--cabinet-dir` with a separate directory to export D04 RGB-D, fused points, contact sound, jaw and pad loads, and controls after an optical failure. `CabinetDataset` reads those two diagnostic files. Their distinct schema is rejected by the pilot loader. Add `--cabinet-indexed` with another directory to recover per-pad images and differences at the original indices wherever the optical solver converges. `CabinetOpticalDataset(path, parent_sha)` only returns available pads under `tactile_by_pad`. Rejected optical steps have no image rows. The auditor checks the same G1 solver and loads before export. Run D04 controller experiments in their own directory with `SENSETWIN_D04_GRIP_PILOT=glide96` and add `--attempt /path/to/glide96` to the inspector. Both the original and alternate paired results are preserved separately. For A01–A05 and O01 the inspector writes isolated `native_partial` HDF5 files and verifies every array and audio sample. Their waveforms use independent origins.

Run `scripts/verify_twin26_tactile.py` on the same directories as the audio audit. Use its output as `--tactile-audit` in the review. The original T05 record loses 99.902% of the sampled normal load at the edges of the simulated G1 surface. Its optical and force-driven audio signals are diagnostic only.

### T05 G1 contact geometry trial

Use `collect T05 --pad-pilot g1-face --case 0` in a separate output directory. Supply that directory to `--swipe-pad` in the review and include it in all three sensor checks. This trial uses the G1 top-node dimensions for four contact boxes before simulation, preserving the original pad centre, inertia and material. The original layout-v3 teacher closes its feedback loop on the new forces. Audio uses the controller's 120 Hz pad measurements after each interval. The original asset trial stays visible with its own sensor limitations.

### T03 closed-loop wiping pilot

Use `collect T03 --arm-pilot fr3-wipe --case 0` with a dedicated output directory. Supply it to the review as `--wipe-arm` and to all sensor audits. The current wipe-v6 full controller makes two probes, estimates slope and regulates the wipe on the simulated delayed finger signals. The pilot checks the original verdict with commanded and measured grasps. MuJoCo 3.4.0 and NumPy 1.26.4 are pinned. The archive keeps 1200 Hz servo, contact and effort streams and 200 Hz feedback in `native/wipe`. The 30 Hz loader exposes seven joint angles and jaw opening in metres. Only rapid case 0 on a planar surface has been tested.

### FR3 camera checks

The FR3 pilots for O02, T02 and T03 and the native T01, T04 and T05 runs use the same virtual camera anchored 1 mm outside the modelled D405 front face. This pose is a simulation assumption. The projection report counts near-field and invalid depth pixels for every view, including pixels omitted from the fused cloud. The 30 mm diagnostic band identifies potential obstructions. Review each physical scene before interpreting transient close objects. Use `scripts/reproject_twin26.py` on one completed case at a time with a separate destination. It checks the native signals and locks the primary camera for wrist-only changes. Use the original matching commit for the archived pre-change renderer receipts. The review accepts `--workers` to parallelize readback of existing files.

### T02 closed-loop insertion pilot

Use `--arm-pilot fr3-pdu` only with `collect T02 --case 0` and a separate output directory. Pass that directory to `scripts/inspect_twin26.py --pdu-arm` alongside the current fixture records. Both runs use contact-v14 with MuJoCo 3.12.0 and NumPy 1.26.4. A 3.3.7 diagnostic exhausted the original probe budget. The arm uses the teacher’s decisions on new pad loads and preserves the overload limit. Its compliant parallel slides approximate the fixture. This case seats on the first attempt and leaves four-point probing untested. The archive retains the 2 kHz forces and commands, 100 Hz scoring signals and 30 Hz synchronized windows. See the [pilot report](twin26-pilot.md) for contact coverage and failed controls.

### O02 coupled arm pilot

Keep the default O02 jaw fixture and the separate `--arm-pilot fr3-dimm` run in different output directories. The latter attaches the original parallel pads to the team's FR3 using two driven slides with lumped finger inertia. It uses joint torques, slide forces, the original task scorer and a separate 4 kHz replay with only the initial conditions and motor efforts. This simulation does not reproduce the complete Robotiq linkage. Pass `--dimm-arm` to the inspector to compare the two records. The arm pilot archives its high-rate data in `native/dimm`. The 30 Hz loader uses seven joint angles and the jaw opening in metres.

Use `scripts/verify_twin26_audio.py` on the pilot directories to check the causal Mel boundaries and audio sources. The [pilot report](twin26-pilot.md) documents which attempts to include and how to repeat the checks.

### Rebuild inputs

Use the original team handoff and Audio Engine V2 in the same report directory. Materialize a fresh root. The example assumes a Linux simulation environment with MuJoCo 3.12.0, Newton, OVRTX, the project assets, the audio engine with its SDT library, and a C/C++ toolchain.

```bash
export SENSETWIN_TASK_ROOT=/path/to/new/input-directory
export SENSETWIN_OPTICS_ROOT=/path/to/optics
export WORLDSONUS_ROOT=/path/to/worldsonus-physics
export PHYSICAL_MAPPER_ROOT=/path/to/physical-mapper
python scripts/prepare_twin26.py --report /path/to/Report --root "$SENSETWIN_TASK_ROOT" --optics "$SENSETWIN_OPTICS_ROOT"
uv pip install --no-deps --target "$SENSETWIN_TASK_ROOT/libs" scipy==1.15.3 numpy==1.26.4
uv pip install --no-deps --target "$SENSETWIN_TASK_ROOT/mj337" mujoco==3.3.7
uv pip install --no-deps --target "$SENSETWIN_TASK_ROOT/mj340" mujoco==3.4.0
python scripts/prepare_twin26.py --root "$SENSETWIN_TASK_ROOT" --compile
python scripts/bench.py audit
```

Use `--group team` to materialize only the tactile and omni inputs for a T01 Windows check. The lock covers task inputs. Python packages, native build products and external robot assets are installed separately.

## Sensors

* [Depth and point clouds](../../sensetwin/envs/sim2real_bench/depth_sensor.py) and [optical touch](../../sensetwin/envs/sim2real_bench/tactile_sensor.py) use [shared ray and pose utilities](../../sensetwin/envs/sim2real_bench/sensor_geometry.py). The previous [multimodal sensor imports](../../sensetwin/envs/sim2real_bench/multimodal_sensors.py) remain available.
* [Tactile differences](../../sensetwin/envs/sim2real_bench/tactile_diff.py) and [causal audio windows](../../sensetwin/envs/sim2real_bench/collector_audio_mel.py) determine the observation format. [Sensor history](../../sensetwin/learning/twin26/sensor_history.py) implements the online buffer and interventions shared with evaluation.

## Training

Use all training demonstrations and keep independent test episodes and seeds separate. Official training requires the full current `source.task_id`, matching `source.task_version` and `sim2real_contract.collection_split` set to `train` in the HDF5 manifest. Never relabel old episodes. The debug example below requires an already converted HDF5 archive.

```powershell
python scripts/twin26.py verify-data --dataset data/train.h5 --require-track-modalities
python scripts/twin26.py train --experiment-mode debug --policy act --dataset data/train.h5 --out runs/debug/act-s0 --seed 0 --steps 5 --log-every 1
```

* [Data verification](../../sensetwin/learning/twin26/data_manifest.py) checks timing, resolution, modalities and action round trips. [Window loading](../../sensetwin/learning/twin26/dataset_protocol.py) reads all demonstrations and fits training statistics. Verification writes sibling `.version.json` and `.splits.json` files. The compatibility field `val_episodes` is always empty. Nonzero `val_fraction` and `split="val"` raise errors.
* [Policy registry](../../sensetwin/learning/twin26/registry.py) describes inputs. [Adapters](../../sensetwin/learning/twin26/adapter.py) build models and prepare observations. [Specialist heads](../../sensetwin/learning/twin26/specialist_policies.py) and [modality-specific policies](../../sensetwin/learning/twin26/policies/) share denoisers and encoders. [Event memory](../../sensetwin/learning/twin26/event_memory.py) uses [training-only alignment heads](../../sensetwin/learning/twin26/alignment.py).
* [Training settings](../../sensetwin/learning/twin26/training_config.py), [optimization](../../sensetwin/learning/twin26/trainer.py) and [checkpoint I/O](../../sensetwin/learning/twin26/checkpoints.py) are separate. The in-process trainer writes raw final weights to `last.pt`. It exports final exponential moving average weights with auxiliary heads removed to `deploy_zero_overhead.pt`. It never selects an epoch using test outcomes. The old `--val-every` option only controls logging. Existing `best.pt` files belong to earlier runs.
* [External bridges](../../sensetwin/learning/twin26/external_bridges.py) export all demonstrations and prepare jobs. The [foundation model modules](../../sensetwin/learning/twin26/foundations/) handle source checks, worker transport and weights. The upstream runner controls its own training. Verify that runner's data and checkpoint settings before a real training job.

## Independent tests

Choose a test seed range disjoint from training. The current experts do not implement the live policy stepping API. The live adapter refuses these tasks until that integration is complete. Use `--synthetic-env` only for debug checks.

* [Rollouts](../../sensetwin/learning/twin26/evaluator.py) connect [live or synthetic environments](../../sensetwin/learning/twin26/evaluation/environments.py), [physical outcome checks](../../sensetwin/learning/twin26/evaluation/physics.py) and [matched intervention groups](../../sensetwin/learning/twin26/evaluation/strata.py).
* [Suite validation](../../sensetwin/learning/twin26/suite_config.py) checks timing, modalities and training options. [The scheduler](../../sensetwin/learning/twin26/scheduler.py) includes the training protocol in job fingerprints. Use a fresh output root to keep results from previous protocols.
* Run `python -m pytest tests/twin26 tests/envs/test_collection_v2.py tests/learning/test_jaw6d_physical_capture.py` to check the training and evaluation path. Simulator tests additionally require a compatible Isaac Lab installation and the corresponding local assets.
