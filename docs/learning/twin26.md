# Twin26 experiment code

Start at [the experiment CLI](../../scripts/twin26.py). Run the following commands from the checkout. The first two use only the Python standard library.

```powershell
python scripts/twin26.py list-tasks
python scripts/twin26.py list-policies
python scripts/twin26.py doctor
python scripts/twin26.py plan --suite configs/twin26/track_tactile.json
```

`list-tasks --json` pairs each native ID with a versioned reference for inspection. A shared slot identifies the row only. For instance, A04 uses a spatula in the native catalog and a coffee mill in R1. O03 uses a single arm in the native catalog and a dual-arm proxy in R1. Refer to the full ID or release string when reporting results. Check the source printed by `doctor` because a training-only host can read the JSON catalog without instantiating the simulator.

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
python scripts/twin26.py train --policy act --dataset data/train.h5 --out runs/act-s0 --seed 0 --steps 20000 --log-every 1000
```

* [Data verification](../../sensetwin/learning/twin26/data_manifest.py) checks timing, resolution, modalities and action round trips. [Window loading](../../sensetwin/learning/twin26/dataset_protocol.py) reads all demonstrations and fits training statistics. Verification writes sibling `.version.json` and `.splits.json` files. The compatibility field `val_episodes` is always empty. Nonzero `val_fraction` and `split="val"` raise errors.
* [Policy registry](../../sensetwin/learning/twin26/registry.py) describes inputs. [Adapters](../../sensetwin/learning/twin26/adapter.py) build models and prepare observations. [Specialist heads](../../sensetwin/learning/twin26/specialist_policies.py) and [modality-specific policies](../../sensetwin/learning/twin26/policies/) share denoisers and encoders. [Event memory](../../sensetwin/learning/twin26/event_memory.py) uses [training-only alignment heads](../../sensetwin/learning/twin26/alignment.py).
* [Training settings](../../sensetwin/learning/twin26/training_config.py), [optimization](../../sensetwin/learning/twin26/trainer.py) and [checkpoint I/O](../../sensetwin/learning/twin26/checkpoints.py) are separate. The in-process trainer writes raw final weights to `last.pt`. It exports final exponential moving average weights with auxiliary heads removed to `deploy_zero_overhead.pt`. It never selects an epoch using test outcomes. The old `--val-every` option only controls logging. Existing `best.pt` files belong to earlier runs.
* [External bridges](../../sensetwin/learning/twin26/external_bridges.py) export all demonstrations and prepare jobs. The [foundation model modules](../../sensetwin/learning/twin26/foundations/) handle source checks, worker transport and weights. The upstream runner controls its own training. Verify that runner's data and checkpoint settings before a real training job.

## Independent tests

```powershell
python scripts/twin26.py eval --checkpoint runs/act-s0/deploy_zero_overhead.pt --mode full_episode --start-seed 10000 --episodes 50 --out runs/act-s0/test.json
```

Choose a test seed range disjoint from collection. Use `paired_contact_start` to assess a handoff. Both modes are test conditions. A `--synthetic-env` run checks the software path only.

* [Rollouts](../../sensetwin/learning/twin26/evaluator.py) connect [live or synthetic environments](../../sensetwin/learning/twin26/evaluation/environments.py), [physical outcome checks](../../sensetwin/learning/twin26/evaluation/physics.py) and [matched intervention groups](../../sensetwin/learning/twin26/evaluation/strata.py).
* [Suite validation](../../sensetwin/learning/twin26/suite_config.py) checks timing, modalities and training options. [The scheduler](../../sensetwin/learning/twin26/scheduler.py) includes the training protocol in job fingerprints. Use a fresh output root to keep results from previous protocols.
* Run `python -m pytest tests/twin26 tests/envs/test_collection_v2.py tests/learning/test_jaw6d_physical_capture.py` to check the training and evaluation path. Simulator tests additionally require a compatible Isaac Lab installation and the corresponding local assets.
