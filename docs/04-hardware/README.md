# 04 Hardware

Code: [`hardware/`](../../hardware)

Owns what a robot is: joint/body name expressions, named poses, the articulation cfg assembler, contact sensors, **the
sensor kinds a task config may name** (the camera, the contact sensor and the gel pad, `docs/02-tasks` §13), the
kinematics/IK layer that turns a Cartesian goal into joint targets, and **the camera in full** — its mount, its lens,
the renderer it renders through, and what a frame is once it exists (§4) — plus **what that renderer shades a frame
with**: the light rig, the per-shape paint and the sky it stands in (§9). **A tactile sensor is a third subject and not a
camera**: its elastomer is a soft body rather than a shape, so a run simulates it with Newton's VBD solver and photographs
it with its own ray cast, and the body it puts in that run's own model is §14.5. Newton only, warp-first envs only.
Depends on `docs/01-dependencies` (the `deps` seam); serves `docs/02-tasks`; `docs/03-assets.md` owns USD paths.

| § | Subject | File |
|---|---|---|
| 1, 2, 3 | Where the module sits, the robot definition, kinematics and planning | [robot.md](robot.md) |
| 4 | Sensors and the camera tier — the camera in full | [cameras.md](cameras.md) |
| 13 | Where a camera stands: the placement a run states, and the mounts the shipped sheet states | [placement.md](placement.md) |
| 5, 5.1, 5.2, 5.3, 5.4, 5.5 | The contact model and the grasp | [contact.md](contact.md) |
| 5.6 | Named jaw forces and policy-visible contact resultants | [contact-force.md](contact-force.md) |
| 6, 7, 8 | Tools, limits, interfaces to the other modules | [tools.md](tools.md) |
| 9 | The appearance the renderer draws: the light rig, the per-shape paint and the sky | [appearance.md](appearance.md) |
| 10 | The renderer a camera renders with: the three names, the two this tier carries, and what each is given | [renderers.md](renderers.md) |
| 11 | The lens a prim-reading backend cannot be told about, and what that was measured with | [prim-lens.md](prim-lens.md) |
| 12 | The lens such a backend draws anyway, by resampling a covering pinhole | [lens-reprojection.md](lens-reprojection.md) |
| 14 | The tactile tier: the gel pad asset, the soft body it becomes, the ray cast that draws it, and the run it is in | [tactile.md](tactile.md) |
| 14.2 | The solver: the body this tier builds, the material it converts, and the press a pinned pad reads | [tactile-solver.md](tactile-solver.md) |
| 14.4 | What a pad's frame costs, what a press draws, and what a grid is chosen against | [tactile-numbers.md](tactile-numbers.md) |
| 14.5 | The run a pad needs: the solver it names, and the three writes that attach a gel to a finger | [tactile-run.md](tactile-run.md) |
| 14.6 | The tactile sensor a task declares: its entry, its reads and the panel it gets in a video | [tactile-sensor.md](tactile-sensor.md) |
| 14.7 | What carries the object out of a two-way coupled step, the coupling that resolves it jointly and is the default, and the four breaks a Newton move makes | [tactile-coupling.md](tactile-coupling.md) |
| 14.8 | The two glues a pad may be held by, the third state between them, and which readings it costs | [tactile-glue.md](tactile-glue.md) |
| 15 | Visible-depth point clouds, depth convention and coordinates | [pointcloud.md](pointcloud.md) |
| 16 | Offline contact-event audio | [audio.md](audio.md) |
| 17 | Modal rigid audio, bubble sound and platform validation | [audio.md](audio.md) |
| 14.9 | What a pad's rays are cast at: its own coat, or the scene's shapes, and where a cast at them has to begin | [tactile-sight.md](tactile-sight.md) |
| 18 | Lab-Real2Sim robots, RealSense presets, and calibrated GelSight Mini / XenseWS optical tactile | [lab-real2sim.md](lab-real2sim.md) |
