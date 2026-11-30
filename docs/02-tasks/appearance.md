# 02 Tasks — the appearance a run draws

## 10. The appearance a run draws: the light rig and the per-object paint

A task's **scene** is what the MDP reads; its **appearance** is what a camera draws, and the two are separate statements
because only the first is about the task. `AppearanceCfg` is the second, and it is **inert as declared**: the rig is off
and every draw range is zero, so a task that says nothing here draws exactly what it drew before this existed and
consumes no randomness at all. What a config file turns on is *what may vary about the look of the scene*.

What the tracer reads — the five light arrays, a light with no colour and no intensity, a per-shape albedo, and a
texture that multiplies it — is stated with its own measurements in `docs/04-hardware` §9, and the mechanism is
`hardware/sensors/appearance.py`. This section is the *statement*: the fields, the two scopes, and the refusals.

### 10.1 The rig

`LightingCfg.lights` is a rig keyed by name, each key one `LightCfg`:

| field | what it is |
|---|---|
| `kind` | `"directional"` (parallel rays, one entry for the whole scene) or `"spot"` (a cone at a place) |
| `direction` | the way the light **points** [-], normalised on write; `(-1, 1, -1)` is the renderer's own light |
| `position` | where it is [m], **in the environment's own frame** — a spot's alone |
| `draw` | what an episode may vary about it: `position`, `direction_deg`, `aim`, `chance` |

- **A spot is written once per environment.** The tracer's light array is scene-wide, so a *position* is the only thing
  that can belong to one environment: a lamp stated at `(0.5, 0.0, 1.6)` — 1.6 m over the middle of a table — becomes one
  entry per environment, and each environment is lit by its own lamp. A directional light is one entry whatever the width.
- `draw.position` is a uniform box about the stated position per axis [m]; `draw.direction_deg` is a cone about the
  stated direction [deg], drawn uniform over the cone's **solid angle**; `draw.aim` is `"held"` (keep the direction) or
  `"centre"` (re-aim at `LightingCfg.aim_point` *after* the position draw). Those last two are the two halves of the
  question this feature exists for: *the lamp moves and always points at the workspace* is `aim="centre"`, and *the room
  is lit from elsewhere tonight at the same angle* is a cone draw with no position draw.
- **`draw.chance` is the level control**, because the tracer has no intensity: an inactive light contributes nothing, so
  what the probability randomises is how many lights an episode is lit by. It is named `chance` and not the obvious `on`
  because YAML 1.1 — which the config-file reader parses with — resolves `on`, `off`, `yes` and `no` as booleans, so a
  field by that name could never be set from a file.
- **Two lights on one surface clip.** The tracer sums its lights and multiplies by the albedo with no tone mapping, so a
  key light and a lamp together push a lit face past full scale. The shipped rig therefore declares the key **on** and
  the lamp **dark**, and a run that wants the moving lamp states both: `key.draw.chance: 0.0` and `lamp.draw.chance: 1.0`
  is the lamp-only scene.
- `mode` is when the rig is re-drawn: `"wave"` redraws it when **environment 0** is reset — the runner opens a flight of
  trials by resetting one environment at a time, so the leader's reset is the moment the scene's lighting becomes this
  flight's — and `"run"` draws it once, at the first reset. One lighting per episode, or one per collection.

### 10.2 The paint and the map

`AppearanceCfg.paint` and `AppearanceCfg.texture` are keyed by a **case-insensitive substring of the shape's label** —
the matching the contact callbacks use (`deps.newton_contact._select_shapes`) — and they are separate statements because
they act on separate arrays. A shape's **colour row** is the paint's subject and its **map** is the texture's, and the
tracer **multiplies** the second into the first (`docs/04-hardware` §9): the paint is the hue, the map is the pattern,
and a body drawn both is one body wearing both.

Each `PaintCfg` is a draw about the colour the shape was **built** with: `hue_deg` a hue offset [deg], `saturation` and
`value` multiplicative half-ranges [-]. The row is decoded out of the sRGB encoding the model holds it in
(`deps.visual`), drawn about in linear light, and encoded back, so a value range is a brightness range rather than a
gamma accident.

Each `TextureCfg` is a map the shape may wear:

| field | what it is |
|---|---|
| `pattern` | `"asset"` for the map the shape's own asset binds, or a generated one: `"checker"`, `"stripes"`, `"gradient"` |
| `chance` | the probability the shape wears that drawn map rather than its asset's own [-], in `[0, 1]` |
| `repeat` | the UV tiling `(u, v)` [-]: how many times the map repeats across the surface |
| `repeat_jitter` | half-range of a multiplicative draw on each tiling factor [-], in `[0, 1)` |
| `size`, `squares` | edge of a generated map [px] and squares across it [-]; ignored by `"asset"` |

- **A map lands only on a surface that has one.** The tracer samples a texture on a mesh with per-vertex UVs, so an entry
  whose expression matches only flat bodies — a table, a cup, any primitive — is refused **by name** when the environment
  is built, listing the shapes of that scene which can wear a map. The scene's painted object is the one that can, and
  whether a scene carries it is a **scene** setting a config file states: `scene: {vase: true}` is the object,
  `vase: false` or leaving it out is no object, and a full block is an object of one's own. The field is
  `RigidObjectCfg | bool | None`, and `true` becomes a config when the scene is bound (`tasks.kit.bind_asset_paths`, the
  last moment before the scene is built) — because what the object *is* is a path into the local asset cache, and a
  config is built without asset I/O. Nothing else this project builds carries UVs.
- **`repeat` is the whole of a map's placement**, because it is the whole of what the tracer reads about one: its texture
  data holds the image and this factor, with no offset and no rotation. Tiling is what a draw can vary; where the map
  *sits* is the asset's own UV set, and nothing at run time can change it.
- **`chance` is the level control**, as it is for a light: at `1` every episode draws the map, at `0` none does. An entry
  of `pattern="asset"` with `chance` below `1` is refused, because the draw would choose between the shape's own map and
  the shape's own map — a setting that never lands. That same entry at `chance=1` with no tiling draw is the one **held**
  entry: it asks for the map that is already there, which is why the shared kit can declare the painted object's key
  whether or not a scene carries the object, and why a file can set it.
- **One image per (body, episode), one upload per (image, tiling).** The environments of a wave wear the same drawn
  pattern — the map is per (shape, world) but the pixels are the body's — and the writer deduplicates the upload, because
  a map is megabytes and a tiling is two floats.

- **The keys are the family's.** The shared kit declares the table it builds and each family declares its own objects
  (`MoveCupCfg` its cups, `CubePlateCfg` its cube and plate), because a config file *merges* into the mapping a class
  body declares and cannot add a key: `appearance: {paint: {Cup_: {hue_deg: 25}}}` is a setting, and an expression for a
  body the task does not build is refused by name. An expression that matches no shape of the built scene is refused when
  the environment is built, naming the entries that did match.
- **Both are per environment** where the rig cannot be: a shape's colour and its map's table row are per (shape, *world*),
  so 32 environments in one flight wear 32 paints and 32 map rows. A reset draws for the environments it covers and
  leaves the others.
- Rows are read once and held. A paint write rewrites them, so a reader that re-read them per episode would draw about
  the colour it wrote last time and drift, instead of drawing about the authored one.

### 10.3 When it is drawn, and from which seed

`ManipulationTaskEnv` draws at the end of its reset chain, after the family has resampled its own layout, from the same
random stream: the runner seeds each trial (`tools/run_task.py`, `torch.manual_seed(seed_of(trial))`), so an episode's
appearance is a function of that trial's seed and this config exactly as its object layout is, and a collection is
reproducible from `--seed`. **The draw is not written into the episode record** — the frames are the record of it, and the
seed and the config reproduce it.

That draw is one public call, `ManipulationTaskEnv.draw_appearance(worlds=..., generator=..., redraw_lighting=...)`, and
the reset chain is one caller of it: it draws the paint and the maps of the worlds it is given, and the **scene-wide** rig
only when asked, because one light array serves every environment and redrawing it is a decision about the flight. A
caller outside the reset chain states its own `generator`, which is what makes a *variant* reproducible without a trial —
an episode's look is a function of its seed, and a replayed one's of the stream it is handed (`docs/11-recording` §9).

The appearance is resolved once, when the environment is built, **from the backend that reads it**: the tracer's state
comes from a camera sensor, a prim-reading backend's from the stage itself (`docs/04-hardware` §9.1), and a task with no
camera view builds no renderer, so it has nothing to draw one into and the tier costs it nothing.

**The statement is in the task's manifest** (`TaskSpec.metadata["appearance"]`, read off the config by
`tasks.spec.stated_appearance`), so two collections that differ only in what an episode may vary about the look of the
scene are two datasets with two `spec_hash`es — the argument the camera views and lenses already make
(`docs/09-policy` §4). An inert appearance is stated too, because "nothing varies" is the answer a reader is looking for.

### 10.4 What is refused

- an unknown light kind, a zero direction, an unknown `mode` or `aim`, `chance` outside `[0, 1]`, a negative position
  range, a `direction_deg` outside `[0, 180)`, a hue outside `[0, 360)`, a `saturation`/`value` outside `[0, 1)`; an
  unknown map `pattern`, a `repeat` factor at or below zero, a `repeat_jitter` outside `[0, 1)`, a map `size` under 2 px
  or a `squares` count under 1;
- **a position, or `aim="centre"`, on a directional light**: the tracer reads a directional light's direction alone, so
  either would be a setting that never lands;
- **`aim="centre"` beside a `direction_deg` draw**: aiming replaces the direction the cone is drawn in, so the two are
  one answer too many;
- **`aim="centre"` on a spot standing exactly on the aim point** with no position draw: the direction it would be aimed
  in is the zero vector;
- **`pattern="asset"` with a `chance` below `1`**: the draw would choose between the shape's own map and the shape's own
  map;
- a paint entry, or a texture entry **that draws** — a held one is a declaration a family carries and refuses nothing
  (§10.2) — whose expression matches no shape of the built scene, or matches only shapes that carry no UV set, which is
  a map with nowhere to land and is refused with the shapes of that scene which *can* wear one;
- a sky whose radius is not positive, whose segment count is under 4, whose `image` is not a file this machine can read,
  or which is stated beside no camera view; and, when the scene is built, a radius that does not enclose it (§11).

Every one of them is raised while the config is being built, or when the environment is — never at the first frame.

### 10.5 What the tests measure

`tests/tasks/test_appearance.py` is the statement and the light rig: the cone's domain, aiming, the two scopes, the
probabilities, the rig's refusals and the tracer's two kinds. The paint it draws is `tests/tasks/test_appearance_paint.py`,
the map patterns, the tiling draw and the held entries are `tests/tasks/test_appearance_texture.py`, and the sky is
`tests/tasks/test_appearance_sky.py`; each carries its own refusals. `tests/tasks/test_config_file.py` states a whole
appearance from a file. `tests/integration/test_appearance_render.py` holds the live renderer to it, on the play scene at
**two** environments, and is where this section's lighting and paint numbers come from.
`tests/integration/test_vase_render.py` is the scene that carries the painted object, and is where this section's map
numbers come from: read off the built scene it is 0.33 % of the frame, a map written after the scene is built is what the
next frame draws, and a stated `TextureCfg` on it is what reaches the tracer. The first file requires, in order:

- the renderer lights the scene from **one directional light** of its own — pointing from `(-1, 1, -1)` — whatever the
  kit's `DomeLightCfg` says, read back off the built scene rather than assumed;
- a rig that **holds that direction** redraws the same frame, to within the render-to-render floor the fixture measures
  for itself — it requires that floor under **2** of 255, and every "nothing changed" assertion below is against that
  same bound, because an idle arm still settles between two renders;
- a lamp moves its own environment's frame by **more than 8** of 255, and removing it leaves the environment that does
  not own it within **2** of its lamp-less frame — one lamp, one table;
- a cup painted magenta in one environment reads magenta at that environment's centre pixel (green **under 40**, red and
  blue **over 100** and within **20** of each other) while its neighbour's centre pixel moves by **less than 40**;
- and a checkerboard assigned to *every* shape of the scene moves nothing, because no shape of it carries a texture or a
  UV set to sample one at — the reference asset's cups included, which are meshes and still hold neither
  (`tests/integration/test_appearance_mesh_cup.py`).

A scene may also carry the **painted object** (`tasks.kit.vase_object_cfg`), the one surface the tracer samples a map on:
0.33 % of the scene view, and a map written after the scene is built is the map the next frame draws
(`tests/integration/test_vase_render.py`, `docs/04-hardware` §9). That object is what :attr:`AppearanceCfg.texture` acts
on; a scene without one has no surface to draw a map on, and stating one there is refused by name.

The **sky** is `tests/integration/test_sky_render.py`: the level is the reciprocal §11 quotes, measured on the built
model; a map's bands land in the frame as their own bytes, within 1 of 255, and in the map's own order; the pixels the
ball covers are exactly the pixels that moved against the same scene built with no sky; both environments draw the one
ball; and a scene built later in the same process carries none. `tests/deps/test_newton_sky.py` is the mesh and what the
builder is told about it, and `tests/hardware/test_appearance_tier.py` is the level's arithmetic.

### 10.5 Shared tabletop geometry

`scenery: tabletop` loads the curated collection before Newton builds its model,
so its workbench, six props and eight material swatches are visible to both
colour and depth rays. The props are static background objects with bounding-box
colliders; their open cavities are visual geometry, not validated grasp targets.
The scene is fixed for a run seed. Its two light directions and material choices
vary appearance only; no mass or friction is inferred from a texture.
