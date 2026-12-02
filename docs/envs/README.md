# Environments

Environments own task contracts, task-specific physics, scene selection, and assembly of reusable content into runnable scenes.

Source ownership is `sensetwin/envs/`. Task packages may depend on content, robots, sensors, assets, and simulation. They must not depend on execution runtime.

Environments also own the bounded per-environment 3D capture entry used by collection and live policy observations. Its workers consume one immutable sensed snapshot and return results in environment order.

Read [pointcloud-capture.md](pointcloud-capture.md) for the concurrency and retention contract.

Environments use `sensors.vision.camera_frames` when scene construction must read a named camera; they do not import replay or visualization tooling. Live viewer selection belongs to `sim.visualizers`, while replay rendering remains a top-level learning consumer.

Read [entry.md](entry.md) for configuration and reset/step requests, [exit.md](exit.md) for observations and outcomes, and [scenes.md](scenes.md) for the scene boundary.
