# Scene definitions

One-sentence responsibility: define an object or scene as a graph of generic elements and junctions, with the calibration values that make its rendered pressure match the intended physical object.

The framework owns physics; the scene owns the object. A scene definition is an `AssemblySpec` plus the calibration values that a generic element cannot infer: which edge condition, how much support loss, which radiation weighting, how a port is normalized. This is the layer where a legacy `shape` name is allowed to appear; the compiler never reads it.

```mermaid
flowchart TD
  SHAPE["body description<br/>shape · dims · material · boundary · load"] --> TABLE["body_scene: ordered rules"]
  TABLE -->|"first match"| RULE["the family's scene"]
  RULE --> SPEC["AssemblySpec"]
  SPEC --> FRAME["framework compiler"]
  FRAME --> BANK["ModalBank"]
  BANK --> DEBT{"golden canary moved?"}
  DEBT -->|"no"| DONE["parity"]
  DEBT -->|"yes, and explainable"| LEDGER["recorded against the baseline<br/>debt repaid later, or movement carried forward"]
```

## One assembly is one object

An `AssemblySpec` describes one object. Its elements are permanently joined: a panel glued to a rim, a lid over its cavity, a leg under a tabletop. A part that can lift off, slide away or be separated is a different object and therefore a different assembly. This is why a `contact` junction is bilateral and why an assembly has no detach transition. Composition between objects happens above the graph, at the scene or event layer.

A group is that statement one level up: several object specs, each still authored as one object, placed at their poses and solved as one assembly ([contact groups](contact_groups.md)). Each member keeps its own scene; the group's assembly places every id under the member's name, so a reference reads `object.element.port`.

## Where an object may be bound

Every template states its support ports: the places where another object may meet it. For most families they are the same point ports the object is struck at, because the element has one set of face points and the plate element carries no thickness coordinate at all. Three families separate the two sets:

| template | support ports | what they are |
|---|---|---|
| vessel | `floor.ring`, `wall.top` | the rim it stands on and the lip a nested object rests against |
| bowl | `bowl.rim` | the lip, which carries; a resting bowl states its foot through the cap's resting boundary, not as a port |
| rail slab | its two bearing `line` ports and its points | the bearings carry the slab, a point is where it can still be met, and the four rim lines only activate its free-edge coordinates |
| rail baseplate | its two `top` and two `foot` line ports | the faces the slab and the bench meet |
| bench | its strike points and the fixture's two rail lines | the top's face and the lines the fixture stands on |

The box states the points on its top panel, so something can rest on the box. Its frame options bind panel edges inside the assembly; they do not add underside support ports. A scene that declares no support port cannot be bound at all, which is why the field is stated rather than inferred from the contact ports.

## Flat plate

`flat_plate_scene` is the first migrated object. It builds one `plate` element and sets a `PlateProfile`:

- the edge condition (free or clamped);
- the support loss added to the material loss;
- the port weighting and normalization factor;
- whether ports keep the physical modal-mass convention.

The framework's `plate` element knows none of these as a shape; it applies the profile to its Kirchhoff modes. Radiation is not a profile choice: every plate radiates through the coherent aperture, and the scene profile never rescales the radiated pressure. The resulting bank uses unit modal mass, and its pickups and gains are scaled so the existing kernels see the same physical products as the legacy bank. A parity check compares the bank's recorded fingerprint and the golden canaries, not field names.

A body names its support with one boundary from the shape vocabulary, and the plate template turns every name into an edge and a foot loss. The classification is the legacy loss stage's, so a body the legacy compiler accepted reaches its parity test as the same plate.

| boundary | edge | foot loss |
|---|---|---|
| `free`, `nested_in_vessel` | free | none |
| `table_resting` | free | material loss |
| `edge_clamped` | clamped | material loss |
| `fixed_static` | clamped | thickness share of the gauge |
| `rail_supported`, `wire_rack` | free | thickness share of the gauge |

## Flat table

The table is an object like the others, and `table_scene` builds its graph.

```mermaid
flowchart LR
  TOP["tabletop<br/>plate: 12 bending + 3 rigid"] -->|"support at each leg"| LEGS["four legs<br/>axial stiffness · damping"]
  LEGS -->|"foot"| FLOOR["rigid floor"]
  BODY["a body resting on it"] -.->|"mode rows"| TOP
```

The scene enables the plate's three rigid-body coordinates, states the top's face off its normal with open air on both sides, and grounds the top through four `support` junctions at the leg attachment points. Each junction is the post's axial stiffness `E A / L` and a dashpot from a damping ratio, so the top's heave and two rocks are the frame's own modes instead of a plate the legs cannot load. The leg geometry is the workcell asset's: four corner posts measured at 27 by 27 mm and 737 mm tall, attached at 0.41 of each span from the centre, in the aluminium the frame beside them is made of.

A support junction rather than a beam leg is deliberate. Measured on the canary bench, replacing the four supports with four axial `beam` elements keeps the peak within 0.1 dB and moves the frame modes by 5 to 10 percent, at the cost of four elements and eight junctions. What a beam would add is the leg's own bending, and a point port is one scalar channel with no rotation, so a vertical leg can only be attached axially; the legs' bending is outside the port vocabulary, not outside the physics.

The top's bending modes are those of a plate supported at four points, not of a free panel: the legs hold points near the edge, which raises the higher bending modes and lowers their net radiated gain. That is the model's answer for a top attached to a frame.

`flat_table_scene` remains the legless parity reference. It is the same `plate` element with the legacy table calibration, one plate and one `support` junction per supplied leg point, and it is what the parity tests compare against the legacy `flat_table` shape. It is not the object.

The scene's plate basis has nodal lines on its edges, so a support exactly on an edge sees no modal motion. Leg attachment points belong inside the edge, where both the basis and the support stiffness have an effect. This is a limitation of the plate basis, not of the support junction.

The struck-table role reads the same object. The slide receiver looks for the label `plate` and reads the bank's plate wavenumbers; the table family's rule maps each scene coordinate onto that label and keeps the wavenumber the mode carries, so a struck table needs no separate shape.

A `contact` junction is supplied by the scene that composes the table with another element; it is not built into the table template.

## Closed box

`box_scene` is the box's scene: six `plate` elements — top, bottom, two x-walls and two y-walls — and one `fluid` junction whose signed area motions form the cavity volume change. The junction carries both the cavity compliance and a lumped air inertance, so the lowest cavity/panel coupled mode exists without an `air_volume` element. The default has no frame member: each panel's boundary condition remains the one its plate basis states.

Each panel uses a loss-only `PlateProfile`: the profile adds edge and seam loss, while its area ports and radiation stay physical. The legacy single-plate pressure calibration is deliberately not used here, because it folds radiation weights into every port map and would rescale the cavity coupling.

No panel is privileged. The lid is a panel like the four walls and the bottom. Each panel states where it sits and which way it faces, so the one-metre microphone measures its retarded phase from that panel: without a pose the six faces were coincident, and a mode whose panels moved together cancelled to zero gain. The panel also states the box's own cavity behind it, so its outer side is the one that radiates, and a stated panel mass is the stock all six are cut from. The cavity junction resolves one lumped cavity mode, not the higher axial or three-dimensional cavity modes.

### Frame choices are explicit

| option | structure | interface |
|---|---|---|
| unset | six panels and the cavity, unchanged | the plate basis's own boundary condition |
| `frame_section_area_m2=...` | the top panel and one planar rigid `frame` | four scalar full-edge glues using the panel's rigid normal traces |
| `frame3d_section_m=(width,height)` | all six panels and one rigid `frame3d` cage | 24 scalar full-edge glues; the cage shares three translations and three rotations |
| `frame3d_section_m=(width,height), elastic_frame=True` | all six panels and one elastic `frame3d` cage | 24 `frame_line` glues with displacement, along-edge slope and axis twist |

The planar option remains the earlier top-only rigid rim. The three-dimensional option adds twelve rails and eight shared corners around the whole box. Its rigid form has six DOFs; its elastic form gives every corner three translations and three rotations, for 48 DOFs. Each elastic rail uses one consistent axial/Euler–Bernoulli/torsion Hermite element, and the full rail damping matrix is proportional to stiffness. The two frame options are mutually exclusive, and the elastic flag requires a three-dimensional section.

```mermaid
flowchart TB
  subgraph BOX["box_scene"]
    OPTION{"frame option"}
    PANELS["six plate panels"]
    PLANAR["top + planar frame<br/>four edge glues"]
    CAGE["frame3d cage<br/>24 edge glues"]
    CAV{{"one lumped cavity"}}
    OPTION -->|"unset"| PANELS
    OPTION -->|"section area"| PLANAR --> PANELS
    OPTION -->|"3D section"| CAGE --> PANELS
    PANELS -->|"signed area motions"| CAV
  end
  PANELS --> PANELRAD["coherent panel apertures"]
  CAGE --> RAILRAD["coherent rail-surface aperture"]
  PANELRAD --> BANK["one complex gain per assembled mode"]
  RAILRAD --> BANK
```

With the elastic cage, each named panel edge receives six statically condensed boundary coordinates: four Hermite displacement coordinates and two twist coordinates. Channel-dependent across-normal interior bubbles are fixed polynomial enrichments for independent multi-edge fields; their double endpoint zeros preserve the exact Hermite/linear port traces. The `frame_line` glue joins their `[w, dw/ds, theta_axis]` traces to the rail's matching field. Plate-side stiffness comes only from static condensation of the enriched Kirchhoff field, with no tuned twist coefficient; the rail's rectangular Saint-Venant torsion supplies the cage's physical torsional stiffness. Panels remain normal/slope joints with no membrane-transfer channel. [The assembly graph](assembly_graph.md#a-frame-line-carries-displacement-slope-and-twist) states the coordinate construction.

Rail and panel motion radiate through their own coherent apertures and are summed as complex phasors in the assembled mode. The rail surface is therefore part of the same source as the six panels, not an independent power contribution. This is a reduced framed-plate/rail model, not a full three-dimensional shell, and the cavity remains the same single lumped mode.

### Why the default keeps its canaries

The family has moved and its bank is this scene's bank, so the body keeps no rows of its own. The legacy frame rows were a force partition rather than a joint:

```mermaid
flowchart TB
  subgraph V4["legacy family"]
    F4["tap force"] -->|"centre share"| LID4["one lid coordinate"]
    F4 -->|"1 - centre share"| RAIL4["two frame rows<br/>never coupled to the lid"]
  end
  subgraph SCENE["default scene"]
    F["tap force"] -->|"point row"| PANEL["top panel modes<br/>the rim is a node"]
    PANEL -->|"area mean"| CAV{{"cavity air"}}
    CAV --> WALLS["five panels"]
    RAIL["frame rail at the rim"] -.->|"no junction carries work"| PANEL
  end
```

The legacy family's two `frame` rows carried a pickup of `1 - centre`: that is a partition of the strike force at the tap, not a joint, and the rows were never coupled to the lid. Restating the partition would need the strike force to reach a second element, and a port names one element. In the default scene the panels bind no edge ports: the plate's bending basis vanishes on the rim, so this scene receives no work through a rim junction. A rail tied to that unbound rim compiles as a silent mode with a pickup below `1e-12`, and the rendered pressure does not change. A rim strike therefore reaches the panels only through the cavity air, which is why it is 12.8 dB below the legacy partition. Both default box canaries remain unchanged; the `box_edge` canary is an interior strike 14.4 mm from the rim and remains distinct from a true local rim contact.

## Open vessel

`vessel_scene` builds an open cylinder from a `shell` wall, a `plate` floor with the circular planform, an `air_column` and an axial `beam` for the wall-junction family. The floor is glued to the wall at the bottom ring; the floor's area mean is glued to the air column's volume coordinate. A weak `spring` lets the floor drive the wall-junction beam.

```mermaid
flowchart LR
  WALL["shell wall"] ==>|"glue: bottom ring"| FLOOR["circular floor"]
  FLOOR ==>|"glue: area mean"| AIR{{"air column<br/>quarter wave"}}
  WALLJ["wall-junction<br/>axial beam"] -.->|"weak spring"| FLOOR
  AIR -.->|"open top"| TOP["radiation"]
  FLOOR -.->|"point"| CONTACT["contact port"]
```

The model resolves the wall's ring/axial families, two axisymmetric floor modes, five lazy non-axisymmetric floor rim coordinates, the open air column and the wall-junction quarter wave. The floor declares rim orders 2–6 and both joined rings use 16 samples, so every wall harmonic has an independent floor interface instead of aliasing into three sampled directions. The air column is an open-pipe basis, not a cavity cross-section: a cavity remains an `air_volume` with an equivalent area and height. The wall-junction beam matches the legacy quarter-wave frequency and modal mass; the floor coupling is a weak scene calibration, so the scene does not claim rendered-pressure parity. The wall-junction family remains present for every support boundary; making it support-dependent is outside this migration. Pressure loading on the wall and higher cavity modes remain outside this model. The family has moved whole: its compiled scene bank is the body's bank. Strike points no longer become support ports, and the floor rim and lip carry external bindings. A distributed `ring_contact` joins the floor rim to another object's ring, broadcasting a scalar load across the sampled channels and dividing the total stiffness and damping by the channel count so the interface is independent of angular sampling. Scene-owned parallel mount damping is structural loss shared by the body and group paths; the air column receives no mount loss. The body's structural damping scale is applied before mount loss, so changing structural calibration does not rescale the mount dashpot. The moving floor rim restores the wall's ring family; [the assembly graph](assembly_graph.md) states the harmonic coordinate and its sampling invariant.

A cavity's cross-section is not an element kind. The `air_volume` element needs only an equivalent area and height: circular, regular N-gon and general N-gon sections all reduce to that pair in the low-frequency Ritz model, and an oblique cut reduces to a volume and an effective height. The scene computes the equivalent dimensions; a future section shape does not add a new element type.

## Rail-supported plate

The family is three objects: a free slab, the steel baseplate its rails are cut into, and the bench the fixture stands on. `rail_scene` builds the slab with two interior `line` ports across its width, four rim `line` ports and its strike points. The rim ports are named by self-glue junctions: each junction equates one sampled line with itself, so it activates the plate's static-condensed boundary coordinates without adding stiffness, damping or a kinematic constraint. `baseplate_scene` builds the steel plate from the fixture's measured footprint and gauge; its top lines meet the slab and its foot lines meet the bench. `rail_bench_scene` is the table object with the fixture's two lines on its top.

The line stiffness is the legacy Hertz line stiffness from the pre-load, rail radius, radial modulus and board thickness. The formula gives the whole line's stiffness in \(\mathrm{N/m}\); the scene states its per-length density in \(\mathrm{N/m^2}\) on the line port. The group composer binds two line ports with a `line_contact` junction whose density is the series of the two faces', and the compiler applies the line's length weight once. A face that states no stiffness is rigid on that side.

```mermaid
flowchart LR
  SLAB["slab<br/>free plate + two interior line ports"] ==>|"line_contact: rail"| TOP["baseplate top lines"]
  TOP --- BASE["baseplate<br/>steel plate, measured footprint and gauge"]
  BASE ==>|"line_contact: foot"| RAIL["bench rail lines"]
  RAIL --- BENCH["bench<br/>table_scene, four legs"]
  SLAB -.->|"point"| STRIKE["strike port"]
```

The rail lines are inside the plate, not on its rim. The four named rim lines add independent static-condensed coordinates to the slab's nodal Kirchhoff basis, so its own free-edge bending band is present instead of leaving the low band to simply supported modes and rigid settlement. The three rigid coordinates the slab states remain the settlement and rocks the legacy Ritz basis carried as its lowest trial functions, and the line springs couple them to the baseplate. The group's static pre-solve gives every line a positive pre-load; the line stiffness itself is the scene's legacy formula, so it needs no solved load to be stated.

## Thin bowl

`bowl_scene` builds one `cap` element: a spherical-cap shell. Its least audible modes are the lip ring family, the axial family and the lowest axisymmetric cap mode. The cap surface area follows from the lip radius and the depth, so a shallow dish and a deep bowl are the same element with different dimensions. The lip is free or clamped; a bowl resting on a table states a resting boundary and the material of the table it stands on, and the shell kernel adds that foot's indentation and Hertz stiffnesses in series.

```mermaid
flowchart LR
  BOWL["cap<br/>ring · axial · cap"] -->|"point"| STRIKE["strike port"]
  BOWL -.->|"ring"| RIM["rim / support"]
```

The cap reuses the shell ring/axial kernel and adds the axisymmetric cap frequency from the meridional curvature. Its ports state the shell family's point drive, so the legacy pickup is reproduced while the ceramic joint loss of `thin_bowl_shell` is not. A bowl resting on a table is held by a local foot contact that stiffens the shell: the cap's resting boundary states that foot and the table it stands on, so the ring family is stiffened between the free lip and a clamped edge, and a softer table leaves it nearer the free frequency. The legacy `thin_bowl_shell` shape and the cap element must name that shape to call the shared shell kernel.

## Solid block and sphere

`solid_block_scene` and `solid_sphere_scene` each build one `solid` element. A block resolves its three axes and both polarizations plus the statistical Weyl branch that fills the unresolved continuum; a sphere resolves the spheroidal family. The bulk basis is a field on the element (`solid_basis`), not a per-object element kind.

```mermaid
flowchart LR
  SOLID["solid<br/>block or sphere"] -->|"point"| STRIKE["strike port"]
  SOLID -.->|"point / area"| CONTACT["contact port"]
```

The solid element is a lumped reduced model of the bulk modes: the block resolves no nodal shape of its own, so the scene states the family's point drive instead — the face value at the port, weighted by the block's Weyl taper and transit band or the sphere's `1/order` rule and referred to the body's local mass. Both families have moved: the scene reproduces their banks because that drive is the pickup the resonator applied, which is a drive calibration and not a frequency one. A block whose description says its face indents and that it rests on a table states four foot points at its footprint corners, each bound by the Hertz profile its quarter-weight pre-loads, and enables the element's heave and two rocks; the family's own rows then price those modes at the legacy stiffness. A block that is only a member of a group leaves its foot to the group's contact, so the group composes the member alone.

## Wire rack and cylinder

`wire_rack_scene` and `solid_cylinder_scene` each build one `rod` element. The rod resolves four bending modes and one axial mode. The cylinder uses the legacy rod approximation, so it is not a three-dimensional solid. The wire rack fixes both ends and adds a fixed-end loss; the cylinder is free.

```mermaid
flowchart LR
  ROD["rod<br/>bend · axial"] -->|"point"| STRIKE["strike port"]
```

The rod assumes a circular section and a free-free bending root. Its port is a lumped drive, because the legacy rod model resolves no mode shape. Both families have moved: the scene matches the legacy rod frequencies, and the lumped drive reproduces the bank they fed.

## Stair tread

`stair_tread_scene` builds one `thick_plate` element. It resolves four bending modes and four surface-wave modes, with the shear and rotary-inertia correction of thick stock; the fixed-end condition adds a boundary loss. The plate's top face is the radiating area.

```mermaid
flowchart LR
  TREAD["thick_plate<br/>tread bend · surface wave"] -->|"point"| STRIKE["strike port"]
```

The scene has moved: it matches the legacy tread frequencies and drives, so the family's bank is the same bank.

## Porous pad

`porous_pad_scene` builds one `porous` element for a fibrous layer resting on a rigid backing. It resolves four drained-frame compression modes. The mode frequencies, modal masses, weights, porous damping floor and radiation budget reproduce the legacy porous-mat calibration, so this scene is a full bank and rendered-pressure parity case rather than a new approximation.

```mermaid
flowchart LR
  PAD["porous<br/>four compression modes"] -->|"point"| STRIKE["strike port"]
```

The scene is the unloaded pad. A loaded cushion is `loaded_porous_scene`: one `layer` element with `layer_basis="compression"` and a `LayerProfile` carrying the load footprint, depth, mass and material. The layer resolves the three loaded cushion compression modes and reuses the porous calibration, so its bank and rendered pressure match the legacy loaded-porous branch.

```mermaid
flowchart LR
  LOAD["load footprint<br/>depth · mass · modulus"] --> LAYER["layer<br/>compression"]
  LAYER -->|"point"| STRIKE["contact port"]
```

The load body is not an element of the assembly; its footprint is scene data, consistent with the rule that a detachable body is a different object.

## Backed rubber

`backed_rubber_scene` builds one `layer` element with `layer_basis="shear"`. A `LayerProfile` supplies the load footprint radius, the boundary loss of a resting or fixed support, the local mass and the port normalization. The layer resolves one shear coordinate; its mobilized depth, span and area come from the same shear-patch formula as the legacy branch.

```mermaid
flowchart LR
  LOAD["load footprint<br/>scene profile"] --> LAYER["layer<br/>shear"]
  LAYER -->|"point"| STRIKE["contact port"]
```

The scene matches the legacy backed-rubber bank and rendered pressure for resting and fixed supports. The load body is not an element of the assembly; its footprint is scene data, because a body that can lift off is a different object.

## Fixed wall

`wall_scene` builds one `wall` element: a Mindlin panel clamped along its foot. It resolves up to twelve foot-clamped bending modes and reuses the legacy wall Ritz basis and aperture drive, so its mode frequencies and point drives match the legacy wall. Radiation is the graph's physical face radiation, not the legacy Rayleigh aperture with its quadrature phase.

```mermaid
flowchart LR
  WALL["wall<br/>clamped-free Mindlin"] -->|"point"| STRIKE["strike port"]
```

The wall's bank matches the legacy wall's frequencies and point drives; its radiation is the graph's physical face radiation rather than the legacy Rayleigh aperture with its quadrature phase. A wall that stands on a stated table also carries the table's foot transmission: the clamped foot has no junction translation, so it pumps the table by its rotation, and the scene states the table's bending stiffness and areal mass for the calibrated line impedance. The remaining difference from the legacy resonator is the gain normalization it applied, which the graph applies through the physical aperture instead.

## One shape bucket, one scene

`graph/body_scene.py` is the ordered table that turns a body description into
one of these templates. It walks the legacy shape conditions in the legacy
order — a compliant layer on a backing, a porous pad, a bulk solid, a tread, a
rod, a hollow box, a shell, a sphere, a rail-supported plate, a wall, a plate,
and the tabletop family — so a body that satisfies two of them resolves to the
earlier one exactly as it did before. `graph/body_builders.py` holds the call
each bucket makes.

```mermaid
flowchart LR
  BODY["body description<br/>shape · dims · material · boundary · load"] --> TABLE["body_scene<br/>ordered rules"]
  TABLE -->|"first match"| BUILD["body_builders<br/>one template call"]
  BUILD --> SPEC["AssemblySpec"]
  MISS["no rule accepts"] -->|"SceneUnavailable"| STOP["raise"]
  TABLE -.->|"no match"| MISS
```

A scene template also carries its family's point-drive convention: the pickup a port applies to each mode, stated as the local mass, the family's per-mode weight rule and the half factor of the contact. That is a drive calibration, not a frequency one. The mode set still comes from the element, while the drive is the same expression `body/body_modes.py` states for the family, so the assembled bank's pressure `pickup * gain` is the body bank's `pickup * gain / mass` for every mode and every strike port. The solid, shell and cap elements read it; a family that states no drive keeps the element's own port normalization.

The table raises when nothing accepts a body instead of falling back. Every accepted row family takes its mode set from the scene — which frequencies exist, the surface each one moves and the wavenumber it carries — and keeps its drive, loss and pickup calibration in the body stage. A family whose resonator is one whole bank rather than a row list sets `whole_bank`: its compiled scene bank is then the body's bank. There is no migration gate or legacy bank route; each family's retired mode-enumeration branch has been removed rather than shadowed.

A rule reads the whole body description, not the shape alone: the rail rule
fires only for a `rail_supported` boundary with a resolved contact, which is
why it sits before the plate rule. The plate rule then accepts the remaining
plate-shaped bodies and maps each boundary to the legacy edge and foot loss, so
a plate template needs no boundary of its own and a body cannot fall through
the table because of the surface it rests on.

A rule also states the material a family needs, because the table must answer
for every body it is handed. A pad is a fibrous frame carrying slow compression
waves, so a body with no skeleton stiffness or no solid fraction is not a pad
even when its shape says mat; it reaches the plate or table rule by its shape
instead. A mat described with a stiff material is a thin panel for the same
reason. No body falls through to a silent default: either a rule states what the
body is, or the table raises.

## Migration and debt

Every family now takes its mode set from its scene. Intentional physical changes are recorded in the stage's movement table with old and new values, then carried into one reviewed baseline re-record while earlier golden versions remain available as movement references.

A deviation is allowed when the scene cannot express one of the family's inputs, and only that kind of deviation: an object that must be bound to another object the scene cannot compose. The box's panels can now bind to a planar rim or to a rigid or elastic three-dimensional cage, so frame binding is no longer a missing capability. A bowl on a table, a wall pumping its foot into a table and a resting block's heave and rock are also no longer such deviations: their scenes state the foot, the table or the resting boundary themselves. A remaining deviation is recorded against the recorded baseline with its measured move and either the stage that repays it or the movement table that carries it, never as a new baseline, and the property it removes is an expected failure rather than a deleted test.

| family | rule | scene is the template | deviation |
|---|---|---|---|
| flat plate | `flat_plate` | yes | none |
| tabletop | `table` | yes | none |
| porous pad | `porous` | yes | none |
| backed rubber | `backed_rubber` | yes | none |
| block, sphere | `solid_block`, `solid_sphere` | yes | none; a resting indenting block states its own four feet and their heave and rocks |
| wire rack, cylinder | `wire_rack`, `solid_cylinder` | yes | none |
| stair tread | `stair_tread` | yes | none |
| thin bowl | `thin_bowl_shell` | yes | none; a resting cap states its foot and the table it stands on |
| fixed wall | `fixed_wall` | yes | none; a wall on a stated table carries that table's foot transmission |
| rail plate | `rail_supported` | yes | none; the slab names its four rim lines to activate the free-edge bending coordinates |
| open vessel | `open_cyl_vessel` | yes | five independent floor rim harmonics meet the wall's five ring families; mount damping is shared by body and group paths |
| closed box | `closed_hollow_box` | yes | the default scene binds no frame; opt-in planar and three-dimensional rigid/elastic cages share the panel edges without changing the default canaries |

The frame is the part of the legacy model the default box scene deliberately does not restate as a member: its rows partitioned the strike force at the tap. `box_scene(frame_section_area_m2=...)` adopts a planar rigid lid rim, and `box_scene(frame3d_section_m=(width,height), elastic_frame=False|True)` adopts a cage around all six panels. Both are explicit physical choices; both default box canaries therefore remain baseline values, not debt.

A scene template may be calibrated to a specific object; that is expected. The framework must stay free of object names, object-specific conditionals and scene-specific constants.
