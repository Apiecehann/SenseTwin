# 02 Tasks — workbench migration

## 14. Workbench task scope

The migration targets four task families from EmbodiedSWE revision
`433d0ceedc2c5acf58551f4b3502b2cd1c7e8f1b`. Their task mechanics, success
predicates and robot adaptation are under implementation; source availability is
not a claim of task success.

| Family | Required final state |
| --- | --- |
| Bulb | The bulb is upright, aligned with the socket and threaded to seat depth |
| IKEA table | All four legs are seated on distinct studs |
| Egg carton | Three upright eggs occupy distinct pockets, the lid is closed and the scene is settled |
| Fruit slicing | The selected fruit has the target number of separated pieces, all on the board |

The reference bulb uses thread collision geometry. The table locks a seated leg
with a fixed constraint. Slicing uses pre-segmented geometry whose connections
release only when the knife meets the position, orientation and press conditions;
released pieces continue through rigid-body dynamics. This is an explicit
approximation to cutting, not a deformable fracture model.

The requested robot combinations are Franka or Flexiv Rizon 4 with a Panda Hand
or Robotiq 2F-85. Franka with Panda Hand is the first task execution profile.
Registration and asset composition alone do not establish compatibility: each
combination needs a real grasp and task execution check.

Scenery and visual randomization must retain the task's collision geometry and
success predicates. Seeds identify the sampled materials and lighting; a replay
must recover that appearance. A delivery video must show the full control sequence
and be checked against the final task state.

Asset sources are declared under Module 03 §7. The reference repository's
PhysX-specific native views and runtime USD edits require adaptation to Newton;
they are not imported into the simulation environment as a second physics stack.

### 14.1 Factory scenery

Task field `scenery: factory` selects a physics-free factory room and a workbench
with a UV-mapped wood top and metal legs. It requires a stage renderer such as
`ovrtx` and the `embodied_room` and `workbench_materials` asset sets. Decoration is authored after Newton's
model construction; it adds no colliders and keeps the original table collider.
The task seed selects an ambientCG Wood050/051 PBR material, UV offset/orientation,
tint and key-light intensity. The workbench uses a matte roughness constant
with colour and tangent-space normal maps. The CC0 archives are checksum pinned. The original
table is hidden at its imageable root to prevent coincident visible surfaces.
Room ceiling lights are reduced for the close workbench view. An explicit
replay appearance seed redraws these materials and refreshes the stage renderer.
The run tool's default `move-cup-factory.yml` sheet selects this scenery and
OVRTX explicitly (§6). A registered task or another sheet with no scenery field
keeps its existing task scene; selecting a different task does not inherit the
default run sheet's decoration or cameras.

`examples/configs/push-block-factory.yml` selects the same factory scenery for
the push-block task, with a 1280 × 720 scene camera. It preserves the push task's
physics, controller interface and success conditions; `push-block.yml` remains
the small Warp-rendered configuration.

`factory-audio` extends this visual factory with workpiece materials and the
close-task light rig for audio catalogue entries 05–32 (§22).

### 14.2 Concave collision meshes

The pinned upstream replication path replaces every collision mesh with a convex
hull. Task field `preserve_collision_meshes` names USD shape-path patterns that
must retain their source triangles. A scoped dependency adapter excludes those
shapes from approximation while keeping normal replication and solver attributes.
It restores the upstream method after construction, including failed builds.
The bulb's external thread and the socket's internal thread require this path:
a convex hull closes the socket opening and makes insertion impossible.
The bulb episode permits 480 s (14400 control steps at 30 Hz) for repeated
physical regrips and settling, including measured clearance waits on Robotiq.
Its thread collision mesh begins 4 mm above the asset origin; the initial root
is therefore at -4 mm so the bulb starts supported on the tabletop.
Bulb physics refreshes external contacts at every integration substep through the
scoped adapter in docs/01-dependencies §14. Actuator frequency and solver timestep
are unchanged; the additional collision work resolves the fine thread contact.

### 14.3 Egg packing
The arm variant starts three eggs upright in shallow physical staging cups, rather than using the reference humanoid's four sideways eggs. Each convex wall mesh is centred in its own local frame, with its placement carried by the USD transform. Their sloping walls support each egg's rounded end and leave its grasp surface exposed; they do not constrain the egg or move with it. Eggs use ordinary contact against these small supports and the implicitfast integrator to handle the gripper's passive linkage and light objects. It retains the three-distinct-pockets, upright, settled and passive-lid-closed acceptance conditions. Egg and carton geometry, units and pocket tolerances come from the pinned EmbodiedSWE source. Its axial upright check accepts either egg end pointing upward. The controller actuates only the arm and gripper; closing the lid requires contact. The 45-channel privileged state contains three 13-channel object states, lid position/velocity, the active goal and the selected egg index.

The placement waypoint puts the egg origin 50 mm above the carton base before
release, limiting its free fall while leaving room for the fingers. Robotiq's longer
pads grasp 8 mm higher than Panda's to clear the staging-cup walls. During lid
closure its jaws span the hinge axis, so both pads push the face rather than
catching the upper edge with a follower link.

### 14.4 Contact-triggered constraints
Fruit segmentation and table assembly use weld rows allocated before Newton finalization. A cut disables its row only when the live knife edge reaches the corresponding slice plane with the required orientation and downward motion. A table connection is enabled only after a leg seats at a distinct stud and settles; its relative pose is captured at engagement. Runtime changes notify the solver without rebuilding or teleporting bodies. Fruit remains a rigid, presegmented approximation, not deformable fracture.
The edge must pass 10 mm below the live flesh centre, or approach within 1.5 mm
of the board for thin ends. Every fruit piece must be settled at release, and
the knife must be pressing rather than rising; these gates follow the reference.

### 14.5 IKEA-style table
The 550 mm tabletop and four original threaded legs remain at source scale. The arm variant presents the legs upright on the slab and assembles the table upside down. Each leg must turn at least one radian near its own stud, meet the source seat depth, alignment and tilt tolerances, and settle before its fixed connection engages. Connections engage 0.1 mm inside the seat-depth boundary, leaving room for constraint relaxation without changing the original success threshold (tests/tasks/test_workbench_assembly.py). Success requires all four distinct connections, seating and an open gripper. The connection is the reference's seating weld approximation; no body pose is set during manipulation. The episode budget is 1200 s so that repeated physical regrips can traverse the source's 2 mm thread pitch on all four legs.

Before threading, the leg-origin waypoint is 55 mm above the tabletop origin.
The source stud reaches 35 mm and the shaft extends 10 mm below the leg origin,
leaving nominal clearance for lateral alignment. The controller confirms the
measured height and settling, then holds the hand height while aligning the shaft.
The physical entry regression checks clearance against the source collision bounds
and follows the first turn and release (tests/integration/test_workbench_table_entry.py).

Furniture wood uses separate UV-mapped visual surfaces under the existing dynamic
bodies. Their dimensions and transforms match the source slab and shafts; metal
threads and the already-built collision model are unchanged. Seeded material
redraws update both bench and furniture maps.

### 14.6 Shape-specific materials
Migrated assets can declare `contact_materials`, a mapping from shape-path patterns
to stiffness (N/m), damping (N s/m), friction, contact dimension and solver priority.
The optional boolean point_contact selects ordinary contact for matching shapes
while preserving their SDF and original triangles. Overrides affect only matching shapes.
These overrides follow body-wide defaults and must match actual shapes. Robot binding preserves these task-object material defaults; Robotiq's contact-dimension treatment is scoped to its own pads; their normal stiffness and damping still follow the task defaults. Fine
threads use sliding contact, while gripper contact can resist rolling and torsion;
the cube's measured rotational-friction coefficients do not describe screw threads.
Thread surfaces use 250000 N/m stiffness and 100 N s/m damping: a 2.5 N
axial load then corresponds to 10 micrometres of elastic displacement rather than
the 1 mm displacement of the generic 2500 N/m contact model.
Table thread shapes use point contact while Panda fingers and shafts retain
hydroelastic contact. The bulb's fine thread/socket shapes also use point contact, preserving their
concave meshes; glass and gripper surfaces retain hydroelastic contact. Bulb
integration uses implicitfast and refreshes contact at each integration substep. The table uses a 0.25 buffer fraction for the
remaining shapes; this is an allocation setting, not a change to thread geometry.
The fruit source declares compliant contact at 1500 N/m and 75 N s/m.
Fruit, knife, Panda fingers and board retain hydroelastic contact with the implicitfast
integrator. The board participates in the distributed contact model so the light,
connected pieces settle without point-contact chatter. The cutting controller corrects the measured knife pose through the
current grasp transform, rather than assuming a perfectly rigid grip. After separation,
it retreats vertically from the captured knife pose and waits for measured clearance
before moving sideways; freed pieces cannot drag its retreat target.
The slicing Panda profile uses the reference robot binding's 10000 N/m gripper
stiffness, 200 N s/m damping and 160 N effort limit. Blade contact and handle grip
have separate materials; the compliant fruit selects its contact parameters against
the rigid blade. These values are model parameters, not hardware safety limits.
The cutting episode allows 300 s for measured cutting, withdrawal and retries.
Table assembly and slicing use ordinary contact for Robotiq's original box pads.
Their two driver joints use 50 N m/rad stiffness, 5 N m s/rad damping and a
2.5 N m effort limit each: the symmetric-driver equivalent of the pinned Menagerie
model's half/half tendon and 100/10 position/velocity bias with 5 N m total limit.
This task binding preserves the source linkage and avoids applying the Panda
hydroelastic pad treatment to Robotiq. Slicing pads use soft-finger contact
(condim 4) with a 5 mm torsional-friction length. Their source priority exceeds
the knife handle's, so sliding-only pads would suppress its torsional resistance.
The finite patch resists rotation of the freely grasped knife without a weld.
Bulb Robotiq pads also use condim 4 with a 5 mm torsional-friction length:
their higher source priority must not disable the glass's angular contact.
They retain hydroelastic contact and the gentler drive; the original threaded
surfaces keep their separate sliding-only material. Egg packing retains its gentler drive.


The collision buffer follows the rigid solver contact capacity per environment,
including the rigid half of a coupled rigid/soft solver.

### 14.7 Offline acceptance and spec identity
All configurable success thresholds are recorded in the task specification.
Changing a seating, alignment, release, motion or hold threshold changes its hash.
The pure TaskState interface accepts task-specific aggregate measurements in
task_values: packing uses occupied/seated counts, lid angle (rad), lid speed
(rad/s) and maximum egg speed (m/s); table assembly uses attached/seated counts
and maximum leg speed (m/s); slicing uses cut-plane and contained-piece counts
and maximum piece speed (m/s). Bulb evaluation also requires accumulated thread
turn (rad) and angular speed (rad/s). Missing measurements do not count as success.
These per-state checks do not reconstruct a hold interval; runtime termination
requires the configured number of consecutive valid control samples.

### 14.8 Explicit body mass
An explicit spawn mass or density applies even when a referenced rigid body lacks
USD MassAPI. The dependency adapter supplies that schema before the upstream
mass writer runs, within scene construction only. Existing mass schemas retain
the upstream precedence rules; an unspecified mass configuration changes nothing.
The body mass read from Newton, rather than the config alone, verifies this contract.
