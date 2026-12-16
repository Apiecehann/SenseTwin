# Twin26 experiment code

Start at [the experiment CLI](../../scripts/twin26.py). Run the following commands from the checkout. The first two use only the Python standard library.

```powershell
python scripts/twin26.py list-tasks
python scripts/twin26.py list-policies
python scripts/twin26.py doctor
python scripts/twin26.py plan --suite configs/twin26/track_tactile.json
```

`list-tasks --json` pairs each native ID with a versioned reference for inspection. A shared slot identifies the row only. For instance, A04 uses a spatula in the native catalog and a coffee mill in R1. O03 uses a single arm in the native catalog and a dual-arm proxy in R1. Refer to the full ID or release string when reporting results. Check the source printed by `doctor` because a training-only host can read the JSON catalog without instantiating the simulator.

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

* [Task catalog](../../sensetwin/envs/sim2real_bench/catalog.py) reads [native IDs, embodiments and handoff steps](../../configs/twin26/tasks_twin26.json) and [R1 reference metadata](../../configs/twin26/releases/Twin26-20261215-r1.json) separately.
* [Runtime registry](../../sensetwin/envs/sim2real_bench/sim26_registry.py) builds geometric, tactile, acoustic and omni tasks. The task-specific constructors and assets stay next to the existing simulation code. [The simulation CLI](../../scripts/bench.py) lists available native tasks with `--list`.
* [Collection plan](../../sensetwin/envs/sim2real_bench/collection_v2.py) defines the sampling strata and rejects the incompatible native A04 slot. Follow [capture](../../sensetwin/envs/sim2real_bench/collector_capture.py), [sensor export](../../sensetwin/envs/sim2real_bench/collector_hdf5_sensors.py) and [HDF5 writing](../../sensetwin/envs/sim2real_bench/collector_hdf5.py) when adding observations.

## Sensors

* [Depth and point clouds](../../sensetwin/envs/sim2real_bench/depth_sensor.py) and [optical touch](../../sensetwin/envs/sim2real_bench/tactile_sensor.py) use [shared ray and pose utilities](../../sensetwin/envs/sim2real_bench/sensor_geometry.py). The previous [multimodal sensor imports](../../sensetwin/envs/sim2real_bench/multimodal_sensors.py) remain available.
* [Tactile differences](../../sensetwin/envs/sim2real_bench/tactile_diff.py) and [causal audio windows](../../sensetwin/envs/sim2real_bench/collector_audio_mel.py) determine the observation format. [Sensor history](../../sensetwin/learning/twin26/sensor_history.py) implements the online buffer and interventions shared with evaluation.

## Training

Collect demonstrations with `--collection-v2 train` and independent test episodes with `--collection-v2 test`. The training loader rejects test archives marked by the collector. Supply a training-only HDF5 archive. Keep independent test episodes and seeds separate from demonstration collection. The example uses a new run directory.

```powershell
python scripts/twin26.py verify-data --dataset data/train.h5 --require-track-modalities
python scripts/twin26.py train --experiment-mode debug --policy act --dataset data/train.h5 --out runs/debug/act-s0 --seed 0 --steps 5 --log-every 1
```

* [Data verification](../../sensetwin/learning/twin26/data_manifest.py) checks timing, resolution, modalities and action round trips. [Window loading](../../sensetwin/learning/twin26/dataset_protocol.py) reads all demonstrations and fits training statistics. Verification writes sibling `.version.json` and `.splits.json` files. The compatibility field `val_episodes` is always empty. Nonzero `val_fraction` and `split="val"` raise errors.
* [Policy registry](../../sensetwin/learning/twin26/registry.py) describes inputs. [Adapters](../../sensetwin/learning/twin26/adapter.py) build models and prepare observations. [Specialist heads](../../sensetwin/learning/twin26/specialist_policies.py) and [modality-specific policies](../../sensetwin/learning/twin26/policies/) share denoisers and encoders. [Event memory](../../sensetwin/learning/twin26/event_memory.py) uses [training-only alignment heads](../../sensetwin/learning/twin26/alignment.py).
* [Training settings](../../sensetwin/learning/twin26/training_config.py), [optimization](../../sensetwin/learning/twin26/trainer.py) and [checkpoint I/O](../../sensetwin/learning/twin26/checkpoints.py) are separate. The in-process trainer writes raw final weights to `last.pt`. It exports final exponential moving average weights with auxiliary heads removed to `deploy_zero_overhead.pt`. It never selects an epoch using test outcomes. The old `--val-every` option only controls logging. Existing `best.pt` files belong to earlier runs.
* [External bridges](../../sensetwin/learning/twin26/external_bridges.py) export all demonstrations and prepare jobs. The [foundation model modules](../../sensetwin/learning/twin26/foundations/) handle source checks, worker transport and weights. The upstream runner controls its own training. Verify that runner's data and checkpoint settings before a real training job.

## Independent tests

```powershell
python scripts/twin26.py eval --experiment-mode debug --checkpoint runs/debug/act-s0/deploy_zero_overhead.pt --mode full_episode --start-seed 10000 --episodes 2 --out runs/debug/act-s0/eval_test.json
```

Choose a test seed range disjoint from collection. Use `paired_contact_start` to assess a handoff. Both modes are test conditions. A `--synthetic-env` run checks the software path only.

* [Rollouts](../../sensetwin/learning/twin26/evaluator.py) connect [live or synthetic environments](../../sensetwin/learning/twin26/evaluation/environments.py), [physical outcome checks](../../sensetwin/learning/twin26/evaluation/physics.py) and [matched intervention groups](../../sensetwin/learning/twin26/evaluation/strata.py).
* [Suite validation](../../sensetwin/learning/twin26/suite_config.py) checks timing, modalities and training options. [The scheduler](../../sensetwin/learning/twin26/scheduler.py) includes the training protocol in job fingerprints. Use a fresh output root to keep results from previous protocols.
* Run `python -m pytest tests/twin26 tests/envs/test_collection_v2.py tests/learning/test_jaw6d_physical_capture.py` to check the training and evaluation path. Simulator tests additionally require a compatible Isaac Lab installation and the corresponding local assets.
