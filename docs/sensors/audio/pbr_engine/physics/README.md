# Physics compilation

One-sentence responsibility: compile body geometry, material pairs, scene definitions and authored assemblies into modal banks, contact laws, per-event impact and slide plans, contact groups and the held-receiver response.

```mermaid
flowchart TD
    BODIES[bodies] --> BODY[body/ mode stage]
    BODY -->|"rule in MIGRATED"| GRAPH[graph/ assembly compiler]
    SCENE[scene templates] --> SPEC[AssemblySpec]
    SPEC --> GRAPH
    BODY -->|"rule not migrated"| BANK[bank]
    MODAL[modal/ plate · rail · shell] --> BANK
    MODAL --> GRAPH
    RAD[radiation.py] --> GRAPH
    RAD --> BODY
    GRAPH --> BANK
    BANK --> IMPACT[impact/ plan]
    BANK --> SLIDE[slide/ plan]
    BANK --> GROUP[group/ contact set]
    SPEC --> GROUP
    IMPACT --> GROUP
    LAW[contact law] --> IMPACT
    LAW --> SLIDE
    LOADED[loaded/ receiver] --> RENDER[render]
    STRIKE[strike] --> RENDER
    GROUP --> RENDER
```

## Source ownership

| File group | Owns |
|---|---|
| `bodies.py` | `BodyGeometrySpec` and material binding for a body. |
| `bank.py` | `ModalBank` and its damping-load update. A bank also states whether its radiating surface bounds a sealed air volume, so the impact plan budgets an enclosure from the compiled body rather than from its name, and whether its event drives are mass-normalized mode amplitudes at the contact point, in which case the bank is that point's receptance. |
| `radiation.py` | The retarded Rayleigh apertures: rectangular plate (with an optional off-axis receiver and one plane per face side), circular plate, cylinder wall, spherical cap, solid sphere, tube mouths and preset gain. |
| `radiation_grids.py` | Where a curved or tubular aperture's nodes sit and the area each one carries: the cylinder wall, spherical cap, sphere and tube-mouth quadratures. |
| `sided_kernel.py` | A thin face's second side: its thickness and the environment behind it (`free`, `blocked`, `cavity`), the side weights the aperture sums, and the direction sets the radiated power averages over. |
| `apertures.py` | The one aperture builder per face kind; it turns a face and its modal rows into the surface the gain stage integrates. |
| `face_value.py` | The face shape at a contact, including the finite-contact patch average; the pickup and the aperture read the same shape. |
| `faces.py` | The radiating-face vocabulary: a face's kind, geometry, place and normal, receiver, mode index and optional second side, and the one surface both compilers describe. |
| `assumption_audit.py` | The one radiation assumption (A1), its allowed inputs, the removed second assumptions and the phase-free statistical-source registry. |
| `contact.py` | The pair-level contact law: Hertz coefficient, Hunt–Crossley coefficient and elastic contact time for two materials and bodies. |
| `modal/` | Kirchhoff plate and shell eigenmodes, the mode-shape vocabulary in `shapes.py` that both compilers radiate (panel, beam, disk, one-dimensional cosine, shell lobe), the Ritz wall model, and the weighted quadrature helper. The rail family's coupled Ritz slab/baseplate/bench model is gone; its three objects are graph scenes now. |
| `body/` | Body resonator compilation: geometry stages, mode families, structural loss and the one per-mode gain. Every compiled mode carries the face it radiates from. `body/bench_modes.py` compiles the table object behind a resting body and expresses its assembled modes as rows of that body. `body/graph_source.py` is the one body-side reader of a migrated family's scene: it builds the scene layer's context from a body state, returns the compiled assembly only when the matched rule is in `MIGRATED`, and reads the facts the scene states about the body beyond its modes (an enclosed air volume, a plate point contact). |
| `body/mode_row.py` | `ModeRow`: one mode's label, frequency, pickup, mass, loss and radiating face. |
| `body/gains.py` | The one complex modal gain and the one radiated power, grouped by the face surface they share. |
| `body/environment.py` | The scene statement of which environment a body's faces radiate into: the cavity behind a closed panel, and the open air on both sides of the tabletop. |
| `body/families.py` | The emitted-label to physical-face contract: every label resolves to the face kind it radiates from. |
| `graph/` | The framework vocabulary and compiler (element models, junction assembly, constraint reduction, assembled damping/radiation) plus scene templates that calibrate a generic graph to a legacy object. Each row-calibrated element states the face and physical mass of every coordinate; `CompiledAssembly` carries them per assembled mode. `graph/assemble.py` sums the elements' complex modal gains. `graph/port_signal.py` turns a contact record into a port row and its drive sign. `graph/body_scene.py` is the ordered table from a body description to the template that owns it, including the family facts the body used to read off a shape name (`bench_coupled`, `whole_bank`, `shell_section`, `wall_base_foot`) and the two facts that stay geometric (a body's default strike point and whether its section carries a transverse transit band), so no body stage reads the shape of the body it compiles. Two cross-object reads remain: `body/body_modes_shapes.py` asks the contact's other body for the circumferential coherence weight, and `body/bench_modes.py` reaches the table family's shape through `modal/plate._table_modes`. Both are object-to-object calibration debt for the stage that owns the binding. `graph/body_builders.py` is the template call each bucket makes. A plate states a Craig-Bampton static constraint coordinate for a boundary `line` port a junction names, so a rim can move; a rectangular boundary `point` with a local footprint receives its own coordinate when bound by `contact`, `spring` or `glue`, or listed as a contact port. `graph/contact_patch.py` owns edge-point classification, the compact C² along-edge bump and footprint-resolving composite quadrature; `graph/constraint_modes.py` derives both mode kinds from the plate's own bending energy and `graph/boundary_coordinates.py` appends them. Unnamed and interior points keep the original component. Plate and contact calibration profiles are scene data; the compiler never reads an object name. `graph/scene_table.py` is the table object: one plate that may carry its three rigid-body coordinates, four leg supports, and the top's stated environment and receiver. `graph/scene_rail.py` is the rail family's three scenes: the free slab with its interior line ports, the steel baseplate with a top line and a foot line per rail, and the bench's rail lines. |
| `group/` | The contact set above the assembly compiler: object identity, mass and pose, the connected components of one interval's sustained contacts, the static pre-solve that turns member weights and declared boundary loads into a per-contact pre-load, the namespaced elements and unique ports of a group assembly, the pair row an internal strike drives, and the per-event routing. `group/rail.py` composes the rail family's slab, baseplate and bench from their three scenes. It never reads a `shape` name and never imports render. |
| `impact/`, `slide/` | Per-event contact law resolution, volume radiator terms, mode banks, assembled plans and their stage modules. |
| `loaded/` | Held-receiver state stepping and disk-delay residual radiation. |
| `strike.py` | Complete missing event speeds and contact times from the observation. |

## Contracts

- The engine has one radiation assumption: every resolved surface radiates through the same retarded Rayleigh operator, with one unit-mass normalization, one physical source convention, one one-metre receiver convention and `GLOBAL_MIC_GAIN` as the only free scale. A thin face can carry a second side and one environment per side (`free`, `blocked`, `cavity`), which is a boundary condition of the same integral rather than a second gain: a blocked back images the front, a free back cancels towards a dipole, and a cavity leaves the outer side only. A compiled face states an environment only where the object's role fixes it; `body/environment.py` is where that statement is made. The table states `free`, because both faces of its top see air and its legs, not a baffle, carry the load; a body's own contact face states none, because a contact patch covers only part of it. Phase-free processes (pore jets, fluid shear/bubble streams, granular beds, fracture cascades) are registered statistical sources at the same receiver, not a second radiation model. `assumption_audit.py` registers the inputs and the statistical class; `test_single_assumption.py` fails on a new unregistered radiation assumption.
- Plans are immutable records consumed by render; physics does not read evidence or extraction.
- `compile_body_resonator` normalizes modes to unit modal mass and exposes per-event force pickups.
- `compile_assembly` reduces an authored element/junction graph to one `ModalBank`. Kinematic junctions become constraint rows and spring, fluid (compliance and optional air inertia), support and contact junctions become energy blocks at compile time; the runtime bank has no edge dimension.
- An empty bank is an answer, not a missing value. A `ModalBank` with no mode means every mode the body computed is silent: outside the audio band, a zero-frequency motion, or reduced away by its constraints. Any solved frequency may therefore end in an empty bank — a body with no audible mode, including a perfectly absorbing one, is stated rather than refused. A graph nobody built cannot reach that point: the spec requires an element, and every element states its coordinates.
- `graph/port_signal.py` resolves a contact record to one contact-port row and its drive sign. The port's normal belongs to its face and the record's direction to the force, so the sign follows from the pair; a contact that is not normal to the declared face is rejected rather than silently projected.
- `ModalBank.radiation_gain` is one complex value per mode: its real part is the velocity-channel gain and its imaginary part the acceleration/omega channel. Every aperture lives in `physics/radiation.py` and its builder in `physics/apertures.py`; every body family and graph element takes its gain from it, and no family keeps a second magnitude. A surface is rendered once because it is compiled once: in a group the bench is a member, and on the remaining two-bank path the same surface is summed as one phasor before it is rendered.
- A bank states each mode's surface wavenumber when every mode names one, and `ModalBank.bending_modes` is the mask of modes whose pair is non-zero in both directions. A rigid body motion states the pair zero, and a bank with no stated surface reports no bending mode. Consumers ask this mask instead of reading a mode label, so a plate and a table top with prefixed labels are both recognized as bending surfaces.
- The element vocabulary now includes a circular plate planform, a spherical-cap shell for bowls, solid bulk bases for blocks and spheres, thin rods and rectangular beams, thick plates for treads, a porous pad, a compliant layer and a clamped-free wall, plus open-cylinder shells, air volumes, open air columns and ducts. Line ports carry rail and edge bearings: `line_support` grounds one line against a rigid far end, and a group binds two lines with a two-ended `line_contact` whose stiffness is the series of the two faces'. Each is a reduced modal model, not a mesh. A cavity cross-section is an equivalent area and height, not an element kind.
- The graph is the model interface for new scenes. A scene template chooses generic elements and calibration values; the framework compiler never reads a `shape` name and never imports a scene template.
- A scene also states its support ports: the places where another object may meet it. The set coincides with the contact ports only where a thin object's face points are both where it is struck and where it rests; a vessel states its floor rim and its lip, a bowl its lip, and a block that rests on its indenting face states four corner feet among the ports its own supports bind. A bowl states its resting foot as a boundary of the cap rather than as a port, because the foot is a condition of the shell, not a face another object meets. A spec that names an undeclared port, a repeated port or a cavity coordinate is rejected, so a group cannot bind a place its scene never opened.
- A group member is an id, its scene and the pose that places it. A group's assembly is those specs with every element and junction id under the member's name and every port reference grown one level — `object.element.port` — so the compiler resolves a reference by one rule and two members never collide. The split is at the last separator, which is the port's own.
- A contact record declares its kind — a strike, a hold or a measurement — and the constructor checks the kind against the payload instead of deriving it from a force or a duration, so no threshold can reclassify a contact. A strike carries one impulse, a hold a force history over a span, and a measurement a load with no port identity. The first two are what a group reads; the last is evidence for the legacy single-body path, because a junction needs two named ends.
- The sustained contacts of one interval become contact groups: each connected component of the contact graph is composed into one assembly, pre-solved for its contact loads, compiled once per spec and rendered once per group. A chain is one group, and two blocks on one table are one group with the table as a single member, so its surface exists once. A strike between two members drives the pair row — the difference of their two port rows. A strike whose ends are in different groups drives each side in its own group. A member that moves between contact sets over time is the group switch. [Contact groups](contact_groups.md) states the contract, including the static pre-solve that reads weights and declared loads and never an impulse.
- The static pre-solve closes each group's free body under its members' weights and the declared boundary loads — a gripper preload, a rope or a spring, an external push — and the contact reactions are the unknowns. The normal loads come from one rigid settling plane over the contact points, so a single point carries the whole weight, a symmetric set splits it evenly and an eccentric one loads the nearer corner more, all from the same three equations. A contact that would have to pull is dropped and the system re-solved once; one that still pulls is reported as not supporting rather than given zero stiffness, and a horizontal load past \(\mu W\) reports the group as sliding instead of being linearized as static friction. [Physical models](physics.md) records the algebra.
- A body that rests on the table carries the table object's modes in its own bank while its family is on the two-bank plan. The scene decides which modes exist and what each one radiates; the legacy table calibration keeps the drive and the loss. The bench is therefore the table's top and frame inside the resting body's mode list, not a second bank and not a fixed plate family. A family whose scene can bind states the table as a group member instead, through the contact junction the sustained records name, so the table's modes become the group's modes rather than rows inside one body's bank. The open vessel still carries them as rows until its scene states the contact; the rail slab binds its baseplate and bench as group members.
- A scene becomes a family's template when its bank reproduces the family's recorded fingerprint. A canary that moves because the scene cannot bind its parts is recorded against the current baseline — as debt if a later stage can repay the binding, or in the stage's movement table if the element vocabulary cannot express it — never as a new baseline; until then the family's own resonator remains the fallback. The box is the limit case: its frame rows were a force partition rather than a joint, and a plate's rim is a node of every mode the element can compile, so the frame cannot become a member.
- A migrated family takes its mode set from its scene template — which frequencies exist, the surface each mode moves and the wavenumber it carries — and keeps its drive, loss and pickup calibration in the body stage. A family whose resonator is one whole bank rather than a row list sets `whole_bank` and takes the compiled scene bank as its bank. The body asks `body/graph_source.py` for the compiled scene and reads it only when the matched rule is in `MIGRATED`, so a family moves in one commit and no body stage names a template.
- A scene that puts the contact on a plate point port also states the body's own series compliance: a plate reports each point drive as a mass-normalized mode amplitude, so the assembled bank answers a force at the point with the sum of its modes at the pulse bandwidth. The impact layer adds that sum as the series compliance instead of recognizing a panel model, and a family whose contact the scene does not resolve this way keeps its local compliance.
- The legacy path is a shrinking fallback: the only family still on it is the open vessel, whose floor rim stands in for the table contact and pins the wall's bottom ring. It is deleted, not kept in parallel, once the last rule leaves `MIGRATED`.
- `ModalBank.with_damping_load` is the single RT60/loss re-derivation for a parallel damping load.

## Incoming and outgoing connections

Incoming: render compiles plans from an observation, render's assembly entry compiles an authored spec, and extraction completes event kinematics through `strike.py`. Outgoing: core, material.

## Documents

- [Engine architecture](../README.md)
- [Physical models](physics.md)
- [Complex radiation](radiation.md)
- [One acoustic assumption](radiation_exact.md)
- [Assembly graph](assembly_graph.md)
- [Contact groups](contact_groups.md)
- [Scene definitions](scene_definitions.md)
- [Render](../render/README.md)
