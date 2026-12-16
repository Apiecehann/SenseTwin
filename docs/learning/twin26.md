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

[The task catalog](../../configs/twin26/tasks_twin26.json) defines 16 single-arm and 10 dual-arm tasks. [The input lock](../../configs/twin26/task_files.lock.json) lists the required source files, assets and SHA-256 digests. Some current programs import shared files from earlier team deliveries. These files are dependencies of the selected task. Only that task is registered.

### Run on tx8

```bash
source /home/tione/notebook/tx8/sim/activate.sh
python -B scripts/bench.py --list
python -B scripts/bench.py audit
"$S/collect.sh" A04 0
python -B scripts/bench.py run O04 --out-dir "$(mktemp -d)/playback"
```

The wrapper creates a fresh directory under `$S/collections`. On another machine, set `SENSETWIN_TASK_ROOT` and use `python scripts/bench.py collect A04 --case 0 --out-dir outputs/a04-case0`. The case selects an entry in the original design. The command refuses to overwrite a directory or write into the inputs. A failed physical check returns status 1 and keeps the original verdict. An execution failure is described in the logs. Check `result.json` for ID, version, scope and input lock digest.

* D01, D02, D03, D04 and D06 run the original 30 Hz camera and physics programs. Run these serially on tx8. D01, D03 and D04 require both targets of the matched layout. D05, D07 and D08 save physical state trajectories.
* T01 requires exact reproduction of the pickup trajectory. The supplied reference passed case 1 on Windows. The Linux simulator on tx8 failed the bitwise check. Preserve that check. T02 through T08 use the task-specific contact and motion records.
* A01 through A05 retain the audio engine's build, case ID and outcome. A04 uses the coffee grinder.
* O03 exports the four calibration branches. O04 provides only the approved B playback and model. Use `run` for playback. Neither reports a single pass rate. Check the scope of each task before using the outputs.

The [runners](../../sensetwin/envs/sim2real_bench/current.py) preserve each expert's raw format. Native trajectory collection, a common training archive and a closed-loop policy environment are separate stages. The latter two still require task-specific integration.

### Rebuild inputs

Use the original team handoff and Audio Engine V2 in the same report directory. Materialize a fresh root. The example assumes a Linux simulation environment with MuJoCo 3.12.0, Newton, OVRTX, the project assets, the audio engine with its SDT library, and a C/C++ toolchain.

```bash
export SENSETWIN_TASK_ROOT=/path/to/new/input-directory
python scripts/prepare_twin26.py --report /path/to/Report --root "$SENSETWIN_TASK_ROOT"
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
