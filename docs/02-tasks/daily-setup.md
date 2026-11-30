# 52.10 Four-task setup

This branch contains ChargerSocket, HangMug, ObstaclePickPlace and ClothQuarterFold,
their controllers and collection tools. Models and textures are stored separately
and are not included in this branch. It builds on
the existing Observation-Scaling-Law runtime.

The robot quarter-fold task is still under development. Its separate towel
material preview does not establish robot-task success. A collection plan's
requested count is a target, not a claim that the dataset is complete.

## Environment and source

Use the Linux/Python 3.12 environment and dependency installer described in the
[repository README](../../README.md). Simulation needs an NVIDIA GPU; native
presentation rendering additionally needs the OVRTX dependencies.

```bash
git clone --branch feat/four-daily-tasks https://github.com/Apiecehann/Observation-Scaling-Law.git
cd Observation-Scaling-Law
```

Run the commands below from this repository root, with the project environment
activated. The existing installer and exact-version sheets remain the source
of dependency requirements.

## Required external assets

Before running the tasks, populate these paths beneath the asset-cache root:

| Path | Content |
| --- | --- |
| `models/daily-manipulation/products/` | Approved mug variants, rack, block, plates, textures and `mugs.json` |
| `models/audio-backgrounds/15_Electronics_Lab/Scene.usda` | Laboratory scene |
| `models/audio-backgrounds/Textures/` | Referenced room textures, preserving relative paths |
| `models/audio-tabletops/Wood002/` and `Wood026/` | Color, NormalGL and Roughness maps |
| `models/audio-tabletops/Fabric*/` | At least one complete fabric material for collection |

The cache root defaults to `assets/`; the existing `OSL_ASSETS` override selects
a shared or pre-populated cache. Robot and upstream simulator assets use the
existing asset/dependency setup. A source checkout alone does not provide the
task-specific product and appearance files listed above.

Collection discovers the available background and material library, so changing
that library changes the sampled appearance pool. The live robot towel generates
its visual mesh and fabric textures from source; the separate dense towel preview
uses `examples/towel_preview/run.sh`.

## Task entry points

| Task | Config under `examples/configs/` | Controller |
| --- | --- | --- |
| ChargerSocket | `daily-charger-socket.yml` | `charger_insertion` |
| HangMug | `daily-hang-mug.yml` | `daily_manipulation` |
| ObstaclePickPlace | `daily-obstacle-pick-place.yml` | `daily_manipulation` |
| ClothQuarterFold | `daily-cloth-quarter-fold.yml` | `daily_cloth` |

A state-recording charger run, after dependency and asset setup:

```bash
python tools/run_task.py --task-config examples/configs/daily-charger-socket.yml --controller charger_insertion --mode eval --num-envs 1 --episodes 1 --max-steps 2250 --seed 31 --device cuda:0 --physics-preset precise --no-camera --no-video --view none --deps off
```

Use `python tools/run_task.py --help` for recording and camera options. The
`--deps off` example assumes installation and dependency checks have already
completed. Success criteria and the camera/physics requirements are specified in
[the task design, sections 52?52.9](daily-manipulation.md).

To inspect the collection plan after populating the required asset library:

```bash
python tools/collect_data.py --out data/daily-four --count 50 --seed 20261109 --tasks charger,towel,mug,pick_place --rods 2 --max-consecutive-failures 3
```

Add `--execute` only when the selected tasks' physics and camera checks are
complete. Collection records actions, states, calibrated scene/wrist images,
terminal metrics and source/asset hashes. Existing runs, recordings and datasets
are not part of the source branch.

## Checks and current limits

Task-specific acceptance, collection, geometry, cloth-contact and replay tests
live in `tests/tasks/test_daily_*.py`, `tests/deps/test_daily_*.py`,
`tests/control/test_charger_insertion.py` and the corresponding tool tests.
The tests include negative acceptance cases; script completion alone is not a
successful physical episode.

CPU tests can run without a GPU; some geometry tests require external assets.
They do not
establish full GPU simulation, rendered-video quality or successful collection
of 50 trajectories per task.
