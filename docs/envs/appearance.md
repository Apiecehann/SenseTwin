# Scene Appearance

`sensetwin.envs.appearance` owns what a run's scene **looks like** — the light rig it is lit by, the paint and the maps its bodies wear, and the sky behind them — as a statement separate from the task the scene is.

## What It Is For

A task's scene is what the MDP reads; its appearance is what a camera draws. Stating the second separately is what lets one scene be collected across many looks: a policy trained on one lamp position, one set of object colours and one background learns that look rather than the task. The appearance is therefore **visual domain randomisation**, and its product is the frames in a dataset, not a setting a viewer applies.

A draw is a function of the trial's seed, taken from the same stream the layout is sampled from and applied during the reset chain. An episode's look is therefore reproducible from `--seed` exactly as its layout is, and it is not written into the episode record: the frames are the record of it.

## The Four Statements

| Statement | Scope | When it is redrawn |
|---|---|---|
| light rig | whole scene | once per flight, or on the resets that lead a wave |
| paint | per (shape, environment) | every reset of that environment |
| map | per (shape, environment) | every reset of that environment |
| sky | whole scene | once per run |

The scopes follow the carriers: a light array and a dome are scene-wide, a shape's colour and a map's UV row are per (shape, environment). A wave of many environments therefore wears many paints and shares one rig and one sky.

Every range defaults to zero and the rig is off, so an untouched appearance block draws nothing, consumes no randomness, and leaves every frame exactly as the scene built it. What a run turns on is what may vary.

## How A Renderer Reads It

```mermaid
flowchart LR
    CFG["AppearanceCfg<br/>ranges stated by a config"] --> DRAW["per-episode draw<br/>sampled from the trial seed"]
    DRAW --> TRACER["tracer arrays<br/>light rows, shape colours, map rows"]
    DRAW --> STAGE["USD stage<br/>lights, materials, textures, dome"]
    TRACER --> WFRAME["Warp tracer frame"]
    STAGE --> RELOAD["scene reload<br/>docs/sim/rendering.md"]
    RELOAD --> RFRAME["RTX frame"]
```

A backend that traces rays reads the draw from the tracer's own arrays and needs no other step. A backend that snapshots the stage reads lights, materials, texture files and the dome, and the snapshot is taken before the episode is drawn: **the draw only reaches a frame after the scene is exported again**. That rebuild is stated once, by the backend boundary, and `docs/sim/rendering.md` owns it.

The cost is the rebuild, not the draw: a reset that writes nothing rebuilds nothing, and the sky is written once because its values are the config's rather than a per-episode draw.
