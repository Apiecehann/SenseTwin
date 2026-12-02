# Environments

Environments own task contracts, task-specific physics, scene selection, and assembly of reusable content into runnable scenes.

Source ownership is `sensetwin/envs/`. Task packages may depend on content, robots, sensors, assets, and simulation. They must not depend on execution runtime.

Read [entry.md](entry.md) for configuration and reset/step requests, [exit.md](exit.md) for observations and outcomes, and [scenes.md](scenes.md) for the scene boundary.
