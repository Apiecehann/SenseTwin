# Module 06 — Control

Owns how a run drives a task: the `Controller` protocol, the fixtures (`ZeroController`, `RandomController`),
`TeleportPlaceController`, `PickPlaceScriptedController`, and the vocabulary `CONTROLLERS` / `build_controller`.
A model reaches a run by being wrapped in `policy.adapter.ModelController` (Module 09), which satisfies this module's
protocol structurally.
Depends on `docs/04-hardware` (tool point, IK step) and `docs/02-tasks` (env, action dim 8, obs groups).

| Section | Subject | File |
| --- | --- | --- |
| 1 | Controller protocol | [Scripted control](scripted.md) |
| 2 | Registry and construction | [Scripted control](scripted.md) |
| 3 | Zero and random fixtures | [Scripted control](scripted.md) |
| 4 | Teleport fixture | [Scripted control](scripted.md) |
| 5 | Pick-place phase plan | [Scripted control](scripted.md) |
| 5b | Grasp, lift and carry measurements | [Scripted control](scripted.md) |
| 7 | Assembly pose control | [Assembly](assembly.md) |
| 8 | Contact pushing and passive mechanisms | [Physical control](physical.md) |
