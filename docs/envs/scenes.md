# Scene Boundary

`sensetwin.envs.scenes` owns task-facing scene selection, stage construction, appearance installation, and task-specific lighting refinement.

Reusable object builders, materials, geometry, and scene decoration are content. The scene boundary decides which content a task uses and where it is installed.

A scene edit that a renderer cannot see on its own — an installed scenery, a drawn appearance, an authored deformable mesh — is followed by one scene rebuild, stated through `sensetwin.sensors.vision.stage_reload` (`docs/sim/rendering.md`). A reset whose draw wrote nothing rebuilds nothing.
