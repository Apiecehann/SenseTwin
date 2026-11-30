# 52. Daily manipulation tasks

This suite separates goal completion from the Audio catalogue's acoustic event
demonstrations. Control commands actuate robot joints; object poses are written
only at reset. Success requires observed interaction followed by release and
a measured stability interval. The approved collection requires two seconds for rigid objects and three for cloth. Each task has a dedicated registry ID and YAML config.

| Task | Goal | Closest Audio item and substantive difference |
| --- | --- | --- |
| ChargerSocket | Seat both metal pins of a charger in separate outlet slots; release the adapter. | P2/22 inserts a single key. This scene has two simultaneous pin/slot constraints and a charger shoulder supported by the socket. |
| HangMug | Pass a mug handle over an upturned hook, lower it onto the hook and release it suspended above the table. | P1/02 strikes a metal cup and P1/06 nests a cup in a bowl. Neither transfers support to a hook through the handle. |
| ObstaclePickPlace | Pick the designated object, carry it around a barrier and place it on the target tray while leaving a distractor untouched. | P1/04 drops a block on a plate. The new task requires pickup, an observed collision-free detour and preservation of a distractor. |
| ClothQuarterFold | Start from a single-layer 37 by 37 cm square; execute two diagonal folds and release four aligned layers. | P4/03 folds a cloth with its far edge fixed. Here all vertices remain free and both diagonal folds require actual grasp and lift. |

## 52.1 Geometry and acceptance

Distances are metres; forces are newtons. The charger has a 48 by 32 by 55 mm
body with two 4 by 7 by 22 mm pins spaced 24 mm centre to centre. Socket slots
are physical gaps between solid strips. This is mechanical insertion only;
electrical conduction and mains voltage are outside the model.

Approved geometry uses eight hollow mug variants, six wooden rods in three
alternating tiers, 17.6 cm plates and a 6 cm question block. Mug success requires
the handle to enclose a finite rod segment, that rod to carry the load, and no
table contact after withdrawal. The cup may tilt freely; no weld holds it.

The pick/place barrier is 160 mm tall. From the start side facing +Y, `route_side` selects left (-X) or right (+X).
Plate and table retain their bitmaps with explicit bilinear texel sampling in RTX; the barrier has masonry grain.
Route history accepts either end with the complete object clear of the wall,
below 140 mm centre height. Any measured object/robot barrier load above 0.3 N
or distractor movement above 3 mm invalidates the episode. Four physics
substeps resolve resting contact. The selected object must settle on the target;
observed `actual_route_side` (-1 left, +1 right, 0 absent) determines the collection quota.

The rigid tasks share named measurements in
`tasks/daily_manipulation/rigid_mdp.py`; acceptance includes position,
orientation, pair support force, speed, open fingers, unloaded jaws/palm and
130 mm tool clearance. Completed waypoints alone do not define success.

ChargerSocket supports a seating-based success rule in task sheets with
`charger_success_by_seating: true`. The final prong envelope projects the
rounded collision shape into each slot. The projection uses the extent of
the box core plus the shared collision corner radius. The approach history
remains available as `entry_seen`, measured with the original strict box
envelope above the socket. Seating-based success checks final pin geometry,
seat position and pose, support, release, withdrawal and stability, along
with observed lift and validity. The default task configuration also
requires the strict approach history and box envelope for compatibility.

## 52.2 Running and inspecting

Use the standard `tools/run_task.py` entry with one of the daily task configs
and `--controller daily_manipulation` for the rigid drafts. ChargerSocket uses
`--controller charger_insertion`. The standard recorder retains robot
actions and object states; the named scalar measurements are in the privileged
observation. Rendering uses the task's declared scene camera.

Rigid collection records synchronized scene and wrist images with executed motion and the terminal physical state.
A per-frame projection check rejects trajectories with cropped workpiece geometry in the scene view.
Mug collection targets the middle front rod (ID 2), with target-relative clearance and a smooth 45-degree turn; physical acceptance is checked after release. Walnut grain and ceramic clearcoat affect visual meshes only. The ink mug uses an analytic MDL pattern with a bitmap fallback for other renderers; collection is paused for review.
ClothQuarterFold starts with `initial_fold: flat`: a single-layer 37 cm square with no fixed vertices. `cloth_grid_size` explicitly selects 33 (default) or 65 vertices per side; the geometry hash, state dimensions, material correspondences and replay use that same size. The optional alternating triangulation puts both diagonal creases on mesh edges and is identified in the task geometry hash. It requires two actual diagonal lifts, the released intermediate triangle, four final layers and three seconds of stability. The second pickup checks both material interiors (not shared crease vertices) and refreshes the pinch before descending. Its `cloth_second_grip_q` leaves each finger at 6 mm; capture waits until both fingers settle at the requested physical width, rather than requiring the action's fully closed endpoint. The robot resets above the nominal first corner without generic joint noise; `cloth_approach_clearance` is 6 cm and `cloth_fold_heights` are 14/10 cm, independently of diagonal length. Material exposes independent membrane coefficients: `cloth_stretch_stiffness` maps to Newton's `tri_ke` shear term and `cloth_area_stiffness` to `tri_ka`; `cloth_bend_stiffness`, `cloth_stretch_damping` and `cloth_bend_damping` set the remaining coefficients. Collection multipliers scale those base coefficients. `cloth_contact_damping` sets the cloth contact damping separately from membrane and bending damping, before solver graph capture. Cloth self-contact keeps reciprocal topology exclusions so both edges agree whether a pair is excluded; internal contact force and torque balance are checked independently of robot motion. Grasp springs share stiffness by captured mass, with a timestep stability bound and damping ratio 0.2; every cloth vertex remains dynamic. Measured opening by 1 mm beyond the captured jaw position releases the pinch; reattachment stays disabled until the jaws fully reopen. Release commands increase by at most 0.3 mm per control step and wait for the measured opening to settle. Particle contact and predicted rigid reaction use the same averaged stiffness/damping and geometric friction mixing (	ests/deps/test_daily_cloth_contact.py). A robot-free edge-support/release test checks drape, stretch, table clearance and settling before robot-fold acceptance. After the second release, the fingers withdraw 7 cm along their own axis before rising to the final clearance. Failure waits for converged wrong geometry rather than rejecting a still-falling fold. Placement/path disturbances retain their settings. The view retains two textured faces, a 3.6 mm bound edge and filtered textile detail; §52.8's independent rectangular preview is unchanged.

## 52.3 Upright charger insertion

The active deliverable starts with the adapter upright, with both pins pointing
down and resting on the table. Its centre starts at 49.5 mm. The robot
grasps it from above, raises its centre vertically to 110 mm, translates
horizontally to the middle outlet and inserts straight down. The adapter
keeps its upright orientation throughout; there is no turnover stage.
The lift and horizontal references follow straight segments and advance only while
the measured centre tracks within 2 mm. After seating, the fingers open and
the hand withdraws vertically by 110 mm; release clearance remains measured.

The reference-inspired assets are authored locally: a rounded white adapter,
a black 70 by 320 by 32 mm three-outlet strip, switch, USB face details and
a fixed decorative cord. No downloaded commercial model is bundled.
Each outlet has two actual 4.8 by 7.8 mm gaps. The adapter shoulder rests at
32 mm and its centre is at 59.5 mm, giving 22 mm pin insertion.
The success check requires both pin cross-sections inside their slots, a
prior upright alignment, loaded support, open unloaded fingers, 130 mm
tool withdrawal and two seconds of stability.

The pickup centres the open hand within 0.3 mm and 0.005 rad before closing.
The Franka grasp target includes a 2.2 mm pad-centre correction along the
negative closing axis. Its calibration compares the stationary tool midpoint
with the settled adapter centre during a fixed-position close.
Closure holds a fixed tool target instead of following a pushed adapter.
The lift keeps the captured horizontal origin, using measured object-pose
feedback and a bounded vertical reference. Alignment and insertion use the
same object-pose feedback through robot joint commands.
It does not attach, weld or reposition the adapter after reset. Visual
details such as the USB ports and cord do not add collision surfaces.


## 52.4 Charger reproduction

Run from the repository root in its configured Python environment:

```sh
.venv/bin/python tools/run_task.py --task-config examples/configs/daily-charger-socket.yml --controller charger_insertion --mode eval --num-envs 1 --episodes 1 --max-steps 2250 --seed 31 --device cuda:0 --physics-preset precise --no-camera --no-video --view none --deps off
```

Render the resulting recording with `tools/replay_render.py`,
`--task-config examples/configs/daily-charger-socket.yml`,
`--presentation-config examples/configs/charger-presentation.yml`,
`--presentation-view inspection`, `--render-long-edge 1280` and
`--presentation-out` pointing to a new output directory.

`tests/deps/test_charger_assets.py` checks that the complete rectangular
prong envelope has an open collision channel at all three outlets.
`tests/tasks/test_daily_manipulation.py` rejects unsupported, unreleased,
misaligned and incompletely seated final states.


## 52.5 Product geometry

The charger and strip use separate authored visual surfaces and collision
surfaces. Existing collision dimensions define the grip and insertion path.
The visual model adds a moulded charger seam, recessed USB-C connector with
metal shell and tongue, bevelled pins, distinct recessed outlet panels, a
rocker switch and LED, deep USB sockets, cable strain relief and a smooth
swept cord. All rendered insertion openings remain open through the prong
travel; visual faces may not cover those channels.

The high detail surfaces are owned by `deps/charger_details.py`; the
collision construction remains in `deps/charger_assets.py`. Both are
loaded through the same task asset builder. Rendering and a physical rollout
validate the resulting asset pair.


## 52.6 Matched plug and outlet dimensions

The two 4 by 7 mm metal prongs enter 4.8 by 7.8 mm physical channels,
leaving 0.4 mm clearance per side. A 0.15 mm entrance bevel makes each
visible mouth 5.1 by 8.1 mm. Pin and channel dimensions are shared by
asset construction, visible surfaces and acceptance measurements.
The USB-C port on the opposite end is separate from this fit.

The controller checks the full projected prong envelope before descent,
including tilt and lateral offset. Final seating requires the adapter
centre within 0.4 mm of the seated target, followed by release and stability.


## 52.7 Shared Audio background and tabletop

The laboratory presentation references the Audio background catalogue's
`15_Electronics_Lab/Scene.usda` and the shared `Wood002` tabletop PBR maps.
`assets/models/audio-backgrounds` resolves to the existing background library;
`assets/models/audio-tabletops` resolves to the existing ambientCG material
cache. These are asset links, not regenerated copies of the source library.

The tabletop uses the catalogue preview's 0.65 m UV period, roughness base
0.19 and map scale 0.7, and normal strength 0.22. Five workpiece area lights
reuse the Audio presentation's positions, sizes, intensities and colours.
The referenced room supplies its own furniture, background and room lights.
Decoration adds no physics APIs and preserves the physical table volume.
Only rendering changes; the validated robot and object recording is replayed
without physical integration.


## 52.8 Towel material and motion study

The towel preview is a standalone deformable study without a robot. A rectangular
terry towel measures 0.37 m across and 0.74 m along its length, with a 63 by 125
vertex grid. It starts flat on a table; two small corner patches on one short edge
follow a smooth lifting and folding trajectory, then release. All other material
vertices remain dynamic. Gravity, elastic stretch, bending, table friction and
cloth self-contact determine the free surface motion.

The preview entry is `tools/towel_preview.py`. Its JSON configuration separates
physical dimensions, solver resolution and material coefficients from display
detail. Recorded positions are stored in metres at the configured frame rate;
rendering replays those positions without changing the motion. The output audit
reports stretch, table clearance, material-pair overlap and velocity after release.
The layer audit samples nearest surfaces away from the crease and checks their
order; it does not certify every triangle pair as intersection-free. Grips follow
the measured far-edge drift during descent. Ground contact starts at the configured
material stiffness; the self-contact separation is smaller than a rest-triangle
altitude. Display fibres are attached to the two sides in material coordinates.
The standalone USD asset uses metres and relative texture paths.

The appearance follows the supplied reference photographs: cream terry loops,
coloured vegetable rows, a patterned reverse and red bound edges. The visual
surface has thickness and fine fibres attached in material coordinates. Fibres
are display detail, not individually simulated yarns. The room and tabletop use
the existing Audio background and texture caches. This study is separate from
the unvalidated robot quarter-fold task and makes no robot-task success claim.

## 52.9 Collection and stored fields

`tools/collect_data.py` plans 50 independent successes per task in charger,
towel, mug, pick/place order by default; `--tasks` selects execution order and completed prefixes can be extended.
`--execute` runs the plan; failed attempts do not fill quotas. `examples/collect_data/run.sh` shows all defaults. An interrupted
attempt is inspected before replacement; new attempts require 10 GiB free on both storage volumes.

Every attempt samples object/support poses, mass, friction, camera mounts and
smooth trajectory disturbances. Disturbances taper to zero at contact endpoints.
Background, tabletop and fabric-curtain choices rotate across task boundaries
and stay fixed within a trajectory. Cloth additionally varies stiffness and damping.
Mugs use rod 2 by default; cups, plates and observed left/right detours have balanced quotas. Every scene frame must contain the workpiece.

Each accepted folder contains the original RRD, `episode.h5`, scene/wrist MP4s,
terminal images, resolved config, task spec and source/asset hashes. HDF5 stores
pre-action joint/tool states, actions, path references and perturbations, object
states, post-action contacts/cloth hand wrench, camera calibration/timing and the final
physical state before reset. Gripper actions are dimensionless; lengths are
metres, arm angles radians, forces newtons and timestamps seconds. RGB frames
are stored once as JPEGs in the RRD, not duplicated as float64 scalar channels.
Cloth terminal state also stores actual particle masses/radii, triangle and
bending material arrays, and the soft-contact coefficients used by the solver.
