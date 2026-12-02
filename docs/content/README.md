# Content

Content owns reusable procedural scenes, object geometry, materials, appearance, and recorded USD authoring.

Source ownership is `sensetwin/content/`. Content may use `assets` and simulation backend primitives, but must not select a task, import `envs`, or execute a run.

Read [entry.md](entry.md) for caller-provided scene and asset parameters and [exit.md](exit.md) for the authored content returned to task scenes and tooling.
