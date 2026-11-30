# 04 Hardware — the appearance the renderer draws

## 9. The appearance the renderer draws: the light rig and the per-shape paint

`docs/04-hardware` §4 gives a camera a frame: the mount, the lens, the ray grid, the renderer, the buffers. This section
is what that renderer *shades the frame with* — where a light comes from, and what a surface is made of. The mechanism is
`hardware/sensors/appearance.py` — the tracer's half, stated in `appearance_state.py` (the constants and the five
dataclasses), reaching the tracer state in `appearance_resolve.py`, the model's rows and the paint in
`appearance_rows.py`, the rig and the sky in `appearance_light.py` and the maps in `appearance_map.py`; what a run may
vary about it is `docs/02-tasks` §10.

- **The tracer's light is its own, and the scene's `DomeLight` is not it.** `NewtonWarpRendererCfg.create_default_light`
  (True) makes the renderer call Newton's `create_default_light`, which writes **one directional light** pointing from
  `(-1, 1, -1)`; nothing in this stack imports a light from the USD stage, so the kit's `TaskSceneCfg.light` — a grey dome
  at intensity 1500 — lights nothing a camera draws. Read back off the built scene, the five arrays hold exactly that
  one light and nothing of that prim (`tests/integration/test_appearance_render.py`). They are **public fields of the
  render context**, re-read on every frame, and the shading kernel loops `light_count` (the length of `lights_active`)
  of them per pixel — so a rig *replaces* the renderer's light, and a run that writes none keeps it.
- **A light has no colour and no intensity.** `compute_lighting` returns one scalar, `ndotl * attenuation * visibility`,
  which the shading pass multiplies into the albedo: there is no per-light power term anywhere in the tracer. A rig's
  *level* is therefore **how many lights are on**, and a spot's strength is its **distance** (the falloff is
  `1 / (1 + 0.02 d^2)`). Two lights on one surface **add**: on the declared Newton the shipped cup's lit face reads
  **142** of 255 under the renderer's light and **204** under a lamp, which is the pair
  `tests/integration/test_appearance_render.py` measures. **Both numbers moved with the move** — 124 and a clipped 240
  or more on the Newton this branch started from — and the mechanism the declared Newton adds is the one the texture
  bullet below measures arriving: a visual mesh now carries **per-vertex normals**, and the tracer shades a hit with
  their barycentric interpolation instead of the triangle's own normal (`raytrace.py`), so a curved visual is lit as a
  curve. The two shadeable kinds are `RenderLightType`'s: `DIRECTIONAL`
  (parallel rays, no position) and `SPOTLIGHT` (a cone about its direction — the shading pass clamps between cosines
  0.85 and 0.95, about **32 degrees** half-angle). Shadows are off: the render config's `enable_shadows` is `False`, and
  the per-light flag is read only inside a static branch on it, so no config states one.
- **The light array is scene-wide and the colour array is not.** One rig lights every world, so a directional light is a
  single entry however many environments there are, and a **spot is written once per environment**, positioned in that
  environment's own frame. Measured on two environments 2.5 m apart with a lamp 1.6 m over each table: a lamp moves its
  own environment's frame by more than **8** of 255, and removing a lamp leaves the environment that does not own it
  within **2** of its lamp-less frame — the cone's own cosine cut and the falloff are what keep a lamp to its table. A
  shape's colour is a row per (shape, *world*), so **paint** varies between the environments of one flight where lighting
  cannot.
- **A texture is a pattern over the paint, and the coordinates a map needs arrive with the mesh.** The tracer samples
  `texture_data`/`shape_texture_ids` for a `GeoType.PLANE` and for a `GeoType.MESH` that carries per-vertex UVs, and it
  **multiplies** what it samples into the shape's colour row (`render.py`: `albedo_color = wp.cw_mul(albedo_color,
  tex_color)`), so a map is a *pattern* and the colour is still the row a config paints; that is what makes this tier's
  two draws compose. **Which meshes carry UVs is the declared Newton's doing, and it changed.** Its USD importer loads
  them for a visual mesh — `load_uvs=True`, and per-vertex normals with them — where the Newton this branch started from
  loaded neither and left every mesh with `uvs is None` (`newton._src.utils.import_usd`). Measured on the play scene:
  **88** of its **119** shapes are meshes carrying both, which deduplicate to **44** entries of `mesh_data`
  (`tests/integration/test_appearance_mesh_cup.py`). So a map is no longer held back by the *shape*, and the thing that
  holds it back is that **nothing binds one**: `texture_data` is an empty array on a built scene and
  `shape_texture_ids` is `-1` throughout, which is the state that same test measures.
- **The scene's painted object is the vase**, which `tasks.kit.vase_object_cfg` puts on the table when a scene asks for
  it. It is the one object the tracer has a map for: read off the built scene it is a `CONVEX_MESH` collider and a `MESH`
  of **77,760** points carrying **77,760** UVs and the cached `vase_albedo.jpg`, which the context turns into **1**
  texture and, on the declared Newton, **46** mesh-data entries — **2** of them the vase's own, one per environment, and
  the other **44** the robot's visual meshes, which carry UVs and normals now whether or not anything binds them
  (`tests/integration/test_vase_render.py`). Its own pixels are **432** of the 480 x 270 scene view (**0.33 %**), a
  20 x 34 px region. A converted model file's mesh carries UVs and a texture
  too (`docs/03-assets` §6, `tests/integration/test_model_file_spawn.py`); those two are the routes a map arrives by.
- **The four texture arrays are read every frame, like the light arrays.** `texture_data`, `shape_texture_ids`,
  `mesh_data` and `shape_mesh_data_ids` are public fields of the render context, so a map written after the scene is
  built is the map the next frame samples — measured by writing a black map onto the object's rows and reading its own
  pixels go dark while the rest of the frame does not move (`tests/integration/test_vase_render.py`). That is what a draw
  over them is written against, and why the two above are stated as *where a texture can land* rather than as a limit.
- **`write_texture` writes the table whole, and reads the UV sets not at all.** A row the draw names takes its drawn map
  and every other row keeps the map its asset binds, because `shape_texture_ids` is one row per shape and the table is
  what those rows index: a writer that edited one row would leave the rest pointing into a table it does not own, and a
  draw that states nothing has to change no frame. `mesh_data` and `shape_mesh_data_ids` are deliberately left alone —
  they are the UV sets the renderer built from the meshes, and nothing at run time can give a mesh UVs it does not carry,
  which is why a map on a shape without one is refused rather than written. The image is uploaded **once per image** and
  the entry created once per (image, tiling): a texture is megabytes and a tiling is two floats, so the environments of a
  wave that tile one map the same way share one upload.
- **An appearance is read by the frame that follows it.** The five light arrays, the colour rows and the four texture
  arrays are read by the shading kernel when a frame is drawn, so a rig written at reset is the rig of every frame after
  it, and what a run records is a function of the appearances its resets wrote (`docs/02-tasks` §10.3). The writer
  therefore replaces each array **whole** rather than editing one light: the kernel indexes all five by the length of
  `lights_active`, so a rig of another length is another set of arrays.
- **A sky is geometry, because the tracer's background is a constant.** A ray that hits nothing writes
  `RenderContext.ClearData.clear_color` — one packed `uint32`, folded into the shading kernel as `wp.static`, so it is
  chosen when the renderer is built and there is no direction in it to sample an environment at. What the tracer does
  sample is `texture_data` on a `MESH` with per-vertex UVs, so a sky is a **ball the camera stands inside**
  (`deps.newton_sky`): one shape, non-colliding, static, in the global world group, with `reverse_winding` because the
  tracer culls against the **winding** normal and an outward-wound ball is invisible from within — the frame just keeps
  the flat miss colour. The map is set on the mesh, so the renderer loads it **once**, with the scene, exactly as it
  loads any other mesh's map.
- **Its shading is cancelled rather than avoided.** There is no unlit material either — every non-Gaussian surface is
  `albedo * (ambient + sum(lights))` — so a ball left with its own normals draws the map multiplied by a factor running
  from about **0.05** looking down to about **0.78** looking up: a sky that is dark wherever it is not lit. Every vertex
  normal is pinned to up instead, which collapses that factor to **one number per channel** for a rig of directional
  lights, and the ball's colour row is written as its reciprocal (`hardware.sensors.appearance.write_sky`): **1.2864,
  1.2864, 1.2463** under the renderer's own light, from the ambient term (half the sky colour, 0.4/0.4/0.45, since an
  up-facing normal takes the sky and none of the ground) plus the cosine of a light from `(-1, 1, -1)` against up.
  Measured: a band of the map then lands in the frame as the map's own bytes, within **1** of 255
  (`tests/integration/test_sky_render.py`). A **spot** is deliberately not in that number — its falloff varies across a
  ball tens of metres wide, where `1 / (1 + 0.02 d^2)` is under **2 %** — so a spot rig leaves the sky over-bright by
  that much.
- **The ball is the scene's, not an environment's.** `ModelBuilder.finalize` validates that `shape_world` is
  non-decreasing with the global shapes at either end, and a shape appended in the `MODEL_INIT` window lands after the
  last world with no world context open: a ball per environment cannot be appended without splicing every parallel shape
  list, and one transform cannot stand in N places either. So the sky is one shape of the whole scene, centred on the
  bounding box of its bodies — a property of the collection, like the rig, rather than of an episode or an environment.
  Its cost is the ray that escapes the scene, and its residual is a camera away from that centre seeing the map turned
  by its own offset over the radius: at the shipped 50 m, the shipped camera's 2.2 m is under **3 degrees**. Measured on
  the play scene: the ball is the background of **75 %** of the scene camera's frame, removing it changes exactly those
  pixels and no others, and the frame read costs **0.53-0.66 ms** against **0.62 ms** without it — the ball's own share
  is inside the measurement's noise (timing 240 control steps with a frame read against 240 without, 480 x 270, one
  environment; the noise between two arms is about **0.1 ms**, so the method is a two-arm loop and not a single read).

### 9.1 The same appearance written into a stage, for a backend that reads one

`hardware/sensors/stage_appearance.py` is the second mechanism, over `stage_appearance_names.py` (the stage's own names),
`stage_appearance_lights.py` (the configs, the spawner and the light geometry), `stage_appearance_surfaces.py` (the rows
a draw can name), `stage_appearance_draws.py` (the four writes an episode makes) and `stage_appearance_rig.py` (the state
a scene built): the same draws — the rig, the paint, the maps, the sky —
landing as `UsdLux` prims and shading networks instead of as arrays. It is what `isaac_rtx` and `ovrtx` draw (§10.3), and the draws
themselves do not move because they are values: `sample_lighting` returns `LightState`s, a paint is a colour and a map
is a pattern, whichever appearance reads them. Which one a backend reads is a fact in its own row
(`hardware.sensors.renderers.APPEARANCE_STAGE`, `APPEARANCE_TRACER`, `APPEARANCE_NONE`), so no caller tests a name — and
a run that states an appearance beside a backend whose row says `APPEARANCE_NONE` is refused where its config is built.

A mixed tracer/stage run resolves surface indices separately for each mechanism.
Both surface samplers start from the same random state, while the caller's
generator advances once. Sampling is per mesh, so different mesh decompositions
can still produce different colours across backends. OVRTX reloads its exported stage after appearance edits.

**A light prim has to exist before the camera renders, and that is the one measurement that decides the design.**
`tests/integration/test_isaac_rtx_render.py` measures both halves on every app run: a `UsdLux` light authored *after*
the environment exists moves the frame's mean by **0.26** of 255, and a rig the *scene* built lights it — to a mean of
**65.10** of 255, with the scene's own dome authored to **0**, which is what a rig means, since the tracer's rig
replaces the renderer's own light rather than adding to it. So a rig's prims are **scene entities**
(`tasks.kit.bind_appearance`), and an episode's draw only ever changes **attributes** on them, which does reach the
frame: driving the scene's own dome to intensity 0 takes a lit frame's mean from **228.74** to **1.48** (measured on the
play scene). Geometry and materials are the opposite — a sphere authored after the environment existed appears, and a
`UsdPreviewSurface` bound then to a cup changes its pixels — which is why the paint and the maps are written where the
draw happens. The same test measures that half: painting a cup's own gprim puts **172** magenta pixels in a frame that
had **0**.

**Four smaller differences, all of them a prim's or a unit's rather than this tier's.**

- **A light emits along its own `-Z`.** `light_orientation` builds the rotation that puts `draw.direction` — the way a
  light *points* — on that axis, the same convention `camera_orientation` builds for a camera prim, with a stable helper
  axis instead of a caller's up hint because a light has no roll to state.
- **The level is this backend's own, because the tracer has no intensity.** `compute_lighting` returns one scalar, so
  the tracer expresses level by *how many* lights are on (§9); a USD light has an intensity, so `STAGE_LIGHT_LEVEL`
  states one per kind and `draw.chance` turns a light on or off. Two active lights therefore **add** here where they
  clip on the tracer, and a spot is the tracer's own cone: `SPOT_CONE_HALF_ANGLE_DEG`, written into the prim, because
  the tracer's cone is a fixed clamp in its shading pass.
- **A map is a file.** The tracer multiplies a map into a shape's colour row; the graph this tier writes has no multiply
  node, so the product is baked into the image and the texture reads it with `sourceColorSpace = "raw"` — no decode —
  which is what makes both backends shade the same surface. One file per (image, colour), in one temporary directory per
  process, because a texture is a file and the environments of a wave draw the same one.
- **A sky is the scene's own dome, not a ball.** A `DomeLight` *is* an environment map, so the equirectangular image is
  its `inputs:texture:file` at `latlong`; `SkyCfg.radius` and `segments` are the ball's own numbers and are not read
  here, and the dome's intensity is left alone because it is also the scene's light. The paint's primitive is the
  tracer's own as well — `primvars:displayColor` — with a bound material's diffuse input painted too, because a bound
  material is what the frame is drawn from.