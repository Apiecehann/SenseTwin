# Sim2Real Bench

`sensetwin.envs.sim2real_bench` owns the 26 Bench task definitions and the native batch environment that executes them. A task definition supplies scene assets, episode sampling, success semantics, scripted demonstration behavior and sensor metadata. `BenchmarkEnv` owns the live scene, robot state, observations, actions, partial resets, success latches and episode records.

The environment uses one Newton `InteractiveSceneWarp` with `num_envs` worlds. It does not compose several single-environment runtimes and does not require an evaluation-only observation or action wrapper. Batch model inference, batch physics and per-environment episode completion therefore remain on one control path. `BenchmarkEnvCfg` adds variant selection, tactile enablement and tactile resolution to the normal manipulation config.

```mermaid
flowchart LR
  TASK[BenchTaskDef] --> ENV[BenchmarkEnv]
  CFG[BenchmarkEnvCfg] --> ENV
  ENV --> SCENE[InteractiveSceneWarp]
  ENV --> OBS[policy and sensed observations]
  ENV --> ACT[absolute joint targets]
  ENV --> EVENTS[per-env success records]
  EVAL[scripts/eval.py] --> ENV
  COLLECT[Bench collector] --> ENV
```

## Incoming Connections

Runtime entry points supply a Bench task id, a batch width, the requested simulation device and reset seeds. The collector supplies scripted controller targets through the environment's common `advance` path. Policy evaluation supplies absolute joint and gripper targets with one row per environment.

## Outgoing Connections

The environment returns the standard task spec, observation manager and action manager surfaces, device-resident camera and tactile observations, per-environment episode records, and current scene state. Collection converts those values into its existing HDF5 schema; evaluation converts them into its existing trial and summary records.

## Source Ownership

`benchmark_env.py`, `benchmark_lifecycle.py`, `benchmark_actions.py`, `benchmark_episodes.py`, `benchmark_surfaces.py`, `benchmark_state.py`, `benchmark_scene.py` and `benchmark_config.py` own the runtime contract. `collector*.py` owns scripted dataset collection and HDF5 writing. `harness*.py` owns scripted preview, capture and report artifacts. Task files under `tasks_*.py` own task geometry, controllers, success predicates and episode sampling.

## Sensors

Camera and tactile data use the normal sensor configuration and `read_sensed` path. Bench tactile hardware uses rigid Robotiq or ALOHA finger assets with the calibrated optical tactile renderer and native pair-force monitors; it does not substitute VBD soft-pad entries. The credit-card checkpoint therefore keeps the `scene`, `wrist`, `pad_left` and `pad_right` names and axis order it was trained with.

## Invariants

- A reset touches only the requested environments and does not rebuild the scene.
- A completed episode is drained once, even if later steps continue in the same batch.
- Franka state and action order matches the collected dataset: 22 state channels and 8 absolute joint-target channels.
- ALOHA state and action order matches the collected dataset: 40 state channels and 14 absolute joint-target channels.
- Observed camera names and order are stable for checkpoint validation.
- Tactile names are `pad_left` and `pad_right`; the live tensor includes the batch environment axis.
- Collector width remains one, but uses the same `BenchmarkEnv`, reset, sensor and advance path as multi-environment evaluation.
