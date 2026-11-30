# 02 Tasks — the task contract, the warp MDP library and the observation surface

Code: [`tasks/`](../../tasks)

Owns the task contract (`TaskCfg`, `ObservationSpec`, the `Task` ABC, `TaskEnv`), the warp manipulation MDP library in
`tasks/mdp/`, **the observation surface** — the terms, the groups and the camera group that carries pixels (§3.5) — the
action space and gripper, success/evaluation and the metric channel, registration and manifests, the authoring rules,
and the move-cup reference task.
State: implemented and running under Newton/MJWarp with CUDA-graph capture; scripted control works and the cycle places
the cup — the grip, not the plan, is the marginal part (§7b, §7c).
Deps: `docs/01-dependencies`, `docs/08-runtime.md` (instance width, horizon).

| § | Subject | File |
|---|---|---|
| 1, 2, 2.1, 3, 3.1, 3.2, 3.3, 3.4, 3.5 | The task contract, the warp MDP library, the observation surface | [contract.md](contract.md) |
| 4, 5, 6, 6a | Config example, file layout, config files, the role file | [config.md](config.md) |
| 7b, 7c, 8 | Implementation status, runtime traps, limits | [status.md](status.md) |
| 9, 9.1, 9.2, 9.3 | The second family: one cube, one plate | [cube-plate.md](cube-plate.md) |
| 10, 10.1, 10.2, 10.3, 10.4, 10.5 | The appearance a run draws: the light rig and the per-object paint | [appearance.md](appearance.md) |
| 11 | The sky a scene stands in | [sky.md](sky.md) |
| 12 | A run that builds no camera at all | [config.md](config.md) |
| 13 | The sensors a run carries: one block, declared by kind | [sensors.md](sensors.md) |
| 14 | Workbench task migration scope | [workbench.md](workbench.md) |
| 15 | Physical interaction tasks | [physical.md](physical.md) |
| 16 | Online pouring and generated sound | [pour-audio.md](pour-audio.md) |
| 17, 17.1, 17.2, 17.3, 17.4, 17.5, 17.6, 17.7, 17.8 | Robot physical interactions for audio research | [audio-physical.md](audio-physical.md) |
| 18 | Supported-specimen tapping and contact measurements | [audio-tap.md](audio-tap.md) |
| 19 | Released placement on a disc | [audio-place.md](audio-place.md) |
| 20 | Released block collision and substep evidence | [audio-collide.md](audio-collide.md) |
| 21 | Goal-directed pushing with measured withdrawal | [audio-push.md](audio-push.md) |
| 22–22.3 | Shared audio presentation, offline liquid and constrained display surfaces | [audio-refinement.md](audio-refinement.md) |
| 52, 52.1–52.9 | Charger insertion, mug hanging, obstacle placement and quarter folding | [daily-manipulation.md](daily-manipulation.md) |
| 52.10 | Four-task setup and external asset requirements | [daily-setup.md](daily-setup.md) |

| 53 | Indoor office presentation | [indoor-office.md](indoor-office.md) |

[Charger socket frame and contact recovery](charger-recovery.md) describes §52.10.
