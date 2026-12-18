# Content

Content owns reusable procedural scenes, object geometry, materials, appearance, and recorded USD authoring.

Source ownership is `sensetwin/content/`. Content may use `assets` and simulation backend primitives, but must not select a task, import `envs`, or execute a run.

## Incoming Connections

Task scene assembly, offline asset tools, and render preparation provide a Stage, root path, seed, material choice, object variant, or reusable geometry parameters. Content validates only what belongs to the authored object or scene fragment; task identity and trial policy stay outside content.

## Collider materials

Material profiles carry sliding resistance and rotational resistance lengths for [Bench scene assembly](../envs/sim2real_bench/README.md#contact-materials). Prefer measurements for the relevant material and finish. Identify an engineering estimate when comparable measurements are unavailable. Visual finish alone does not establish mechanical resistance.

```mermaid
flowchart LR
    M[Material choice] --> P[Collider profile] --> B[Bench scene]
```

## Outgoing Connections

Content returns USD primitives or stages, materials, geometry arrays, generated asset paths, and visual decorations. Task scenes consume these outputs through their scene assembly code. Offline tools may use the same API without loading a live environment.

A **deformable visual** is the one kind that stays live: it authors its mesh into the USD stage a renderer draws and drives its per-frame points through that renderer's native binding, so the task's cameras see the simulated surface rather than a static asset. The scene rebuild that puts such a mesh in front of a snapshot renderer belongs to the environment, not here (`sensetwin.sensors.vision.stage_reload`, `docs/sim/rendering.md`).
