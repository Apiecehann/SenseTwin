# Content

Content owns reusable procedural scenes, object geometry, materials, appearance, and recorded USD authoring.

Source ownership is `sensetwin/content/`. Content may use `assets` and simulation backend primitives, but must not select a task, import `envs`, or execute a run.

## Incoming Connections

Task scene assembly, offline asset tools, and render preparation provide a Stage, root path, seed, material choice, object variant, or reusable geometry parameters. Content validates only what belongs to the authored object or scene fragment; task identity and trial policy stay outside content.

## Outgoing Connections

Content returns USD primitives or stages, materials, geometry arrays, generated asset paths, and visual decorations. Task scenes consume these outputs through their scene assembly code. Offline tools may use the same API without loading a live environment.
