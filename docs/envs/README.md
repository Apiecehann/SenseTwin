# Environments

Environments own task contracts, task-specific physics, scene selection, and assembly of reusable content into runnable scenes.

Source ownership is `sensetwin/envs/`. Task packages may depend on content, robots, sensors, assets, and simulation. They must not depend on execution runtime.

Environments also own the bounded per-environment 3D capture entry used by collection and live policy observations. Its workers consume one immutable sensed snapshot and return results in environment order.

Read [pointcloud-capture.md](pointcloud-capture.md) for the concurrency and retention contract.

Environments use `sensors.vision.camera_frames` when scene construction must read a named camera; they do not import replay or visualization tooling. Live viewer selection belongs to `sim.visualizers`, while replay rendering remains a top-level learning consumer.

Task configurations compose SenseTwin's warp-native MDP terms. Before building a manager environment, the task layer asks `sim` to declare the `sensetwin` package root as a warp-native implementation source; this lets IsaacLab 3.0.0 adapt stable configuration structure without searching for duplicate terms in `isaaclab_experimental`.

The 26 Sim2Real Bench tasks use one native `BenchmarkEnv` and `BenchmarkEnvCfg` contract. Its scene is one `InteractiveSceneWarp` with `num_envs` worlds; it exposes model observations, batch actions, per-environment reset and success records through the same surface as every other task. The Bench collector and evaluator consume that environment rather than constructing their own scene loop.

## Incoming Connections

Runtime supplies a task identifier, a typed task configuration, process-level simulation settings, a reset seed, and controller actions. Scene assembly selects and composes content through `envs.scenes`; task packages own their MDP, success predicate, observations, and task-specific physical bindings.

## Outgoing Connections

Environments return observations, rewards, termination information, sensor entities and readings, and task success outcomes. They also expose the live base-frame tool pose and physical gripper opening used by an end-effector policy, convert that opening between metres and the task's normalized gripper command at its configured endpoints, and turn a single end-effector delta into the task's joint/gripper action channel with the existing damped pose servo. Runtime adapts these live values into metrics, diagnostics, and recording rows. Environments do not write run archives and do not import policy or runtime.

Read [scenes.md](scenes.md) for the scene boundary.

Read [sim2real_bench/README.md](sim2real_bench/README.md) for the batch execution contract shared by Bench collection and policy evaluation.
