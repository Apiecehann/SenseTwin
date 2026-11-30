# 02 Tasks — the sensors a run carries

## 13. One sensor block: a sensor is data and its kind is a name

**Every sensor a run builds is declared in the task config's `sensors:` block, and nowhere else.** Python holds three
things and no sensor: the *schema* of an entry, the *kinds* a sensor may be, and the readers that turn an entry into a
scene entity. Nothing else defines one — not the camera tier, not the scene kit, not a task class — so a task config with
no `sensors:` block carries no sensor at all. That is a state a task may be in (§12 reaches it deliberately), and it is
what makes "which sensors this run has" one statement in one place.

```yaml
sensors:
  renderer: newton_warp          # what a camera whose entry names none renders with (the camera half's default)
  entries:
    - name: wrist                # the sensor's own name: an entity, half a prim path, a data key
      kind: camera               # what it *is*: a registered kind, never a class a file names
      role: observe              # what this run does with it; a kind declares which roles it offers
      renderer: newton_warp      # this camera's own backend; left out, the block's `renderer` above
      bind: Robot/panda_hand     # the frame it is bolted to, within one environment
      eye: [0.0, 0.0, 0.0084]    # where it stands in that frame, what it aims at, which way is up
      lookat: [0.0, 0.0, 0.1084]
      up: [1.0, 0.0, 0.0]
      projection: perspective    # its lens: the mode, the angle, and the grid it is sampled on
      fov_deg: 73.7398
      width: 480
      height: 270
    - name: scene
      kind: camera
      role: record
      renderer: ovrtx            # a second camera, drawn by a second backend, in the same process
      bind: world
      eye: [1.62, -1.34, 1.02]
      lookat: [0.56, 0.0, 0.05]
      up: [0.0, 0.0, 1.0]
      projection: perspective
      fov_deg: 58.109208
      width: 480
      height: 270
    - name: contact              # the gripper jaws: the one signal that tells a grasp from a near miss
      kind: contact
      bodies: panda_.*finger
      history_length: 0
      update_period: 0.0
```

**`kind` is a name in a registry, and the registry is Module 04's** (`hardware/sensors/`). A kind is where a sensor's
behaviour lives — which scene field its entry becomes, which roles it offers, what Newton config it builds — so a kind is
code and a file *names* one, exactly as a file names a renderer (`docs/04-hardware` §10) or a policy. A name the registry
does not carry is refused when the config is built, before a scene exists: a run hears about a misspelt kind rather than
about a scene with a sensor missing from it.

**A further kind is a registry row, and a field on the entry class where it brings one.** A kind's code lives beside its
subject in `hardware/sensors/`; what makes it declarable is a row in the registry — the field set its entries may state,
the roles it offers, the scene field an entry becomes, and the Newton config it builds. The one structural cost is that a
block is a list of *one* entry class (`docs/01-dependencies` §5): every kind's fields live on `SensorCfg`, so a kind whose
sensor states something no other kind states adds its field there. Nothing in `tasks/` changes for a new kind — the block
is the statement, and `bind_sensors` asks each entry's own row. `tests/hardware/test_sensor_kinds.py` is that claim
executed: it registers a third kind, loads a sheet that declares one, and reads the entry's own scene field off the scene.

**An entry states its own kind's fields and nothing else.** The registry declares the field set of each kind, and a field
from another kind is refused by name rather than ignored — an entry that set `eye` on a contact sensor, or `bodies` on a
camera, is a statement about a sensor that is not the one being built. The fields are read by the kind's own builder, and
the entry is typed field by field by Module 01's settings mechanism (`docs/01-dependencies` §5) before that: an unknown
key, a wrong type, or a list of blocks where a value belongs is the file's error with the dotted path in it.

**A role is what a run does with a sensor, and a kind declares which roles it has.** The camera kind offers the two of
§6a: `observe` (built, recorded, and one observation group, §3.5) and `record` (built and recorded only). The contact
kind offers **none**, and that is a statement rather than an omission: a jaw reading is not a picture a study may decline
— the controller's grip check reads it, and the failure it catches (a close that found nothing) has no other signature —
so a contact sensor is always built when it is declared, and a role stated for one is refused by name. A study's role
file (`docs/02-tasks` §6a) therefore selects and re-roles the entries whose kind offers roles, and leaves the others
exactly as the task sheet declared them.

**The camera kind is the one with machinery behind it, and it keeps its own vocabulary.** Its entry becomes a scene
entity named `camera_<name>` (`hardware.sensors.camera.camera_entity_name`), because that prefix is what the recording,
the spec and every frame reader already address; its `name` is the *view* of `docs/09-policy` §12. **`renderer` is the
entry's own statement and the block's is the default**: `sensors.renderer` is what a camera whose entry names none
renders with, and an entry that names one renders with that — the same resolution `projection`/`fov_deg` already take,
where an entry's own lens wins over the run-wide one. So one run draws one view with the Warp tracer and another with
the RTX backend, **at the same time and in the same process**, each view shaded by its own renderer; what that costs is
the second backend's device memory and its own rendering path, which is why the two are stated where a reader can
compare them (`docs/04-hardware` §10). The run-wide lens statement ("this run's cameras are fisheyes") stays a thing a
study says once — an entry that states its own `projection`/`fov_deg`/resolution/distortion overrides it for that camera
alone, which is the case a 200-degree wrist fisheye beside a 58-degree scene pinhole needs (`docs/04-hardware` §4).

**A mixed run's statements are per camera, and so are its refusals.** A lens no backend can take is refused for the
camera whose backend cannot take it, so a fisheye beside a prim-reading camera is refused while the tracer's own fisheye
in the same block is drawn; a stated rig, paint or sky is refused by naming the cameras whose backend reads no
appearance this tier writes (`docs/04-hardware` §9.1, §10); and `renderer_paths()` is the union of the paths the run's
cameras draw with, which is what the dependency seam is handed before anything is built (`docs/01-dependencies` §11).

**Every camera states its whole mount, so nothing is inherited and nothing is defaulted.** The two mounts this tier has
carried since before there was a frame to draw them in are *measurements*, and they are now data in the sheet that ships
them (`examples/configs/move-cup.yml`, `docs/04-hardware` §13.1) rather than constants in `hardware/sensors/camera_mount.py`:
the same numbers, the same frame shares, the same 57.4 mm palm clearance, with the comments that say what measured them.
The consequence is the rule: a camera entry that leaves a placement field out is refused by name, because a camera that
inherited a resolution from nowhere would be a camera two runs could disagree about without either of them stating it —
and the disagreement would be in the pixels. `clipping_range` is a field for the same reason it is not a tier constant: a
near plane is a fact about the body the lens sits inside, so it travels with the mount that states it, and an entry that
states none gets the tier's own 5 mm (`hardware.sensors.camera.CAMERA_CLIPPING_RANGE`).

**The contact kind's entry is its body expression.** `bodies: panda_.*finger` is matched against *body* names relative to
the robot, and the sensor reports the net force on each body it selects — the palm is a second entry (`bodies:
panda_hand`) and not a refinement, because a jaw-only sensor cannot see a palm collision and that failure is silent
(`docs/04-hardware` §4). No filter partner is stated: naming the cup would make the signal selective and tie it to a prim
path the asset cache owns. A contact entry's `name` *is* its scene entity — there is no prefix to add — and that name is
what a reader asks the scene for.

**A kind answers what its own `bind` means, because two kinds share the field and mean two things by it.** A camera's bind
is a prim path to a scene entity, which the binder resolves *before* a scene exists so that a mount stated for a frame the
scene does not carry is a config error rather than a camera spawned under a prim nobody meant. A tactile sensor's bind is
a **body name** — the jaw its gel pad is glued to — and only the built model has bodies. `SensorKind.bind_frame` is the
kind saying which of the two it is, so the binder resolves one only where the answer is yes and a pad's bind is checked
where it becomes one (`docs/04-hardware` §14.5).

**The tactile kind is the first whose sensor is this framework's own class.** An entry states the body it is glued to, the
pad's asset, where the pad sits in that body's frame, the pixel grid it is photographed on and the renderer that draws it;
the scene entity is `tactile_<name>` and its `prim_path` is the *body*, which is what gives a pad sensor its environment
count. It offers the one role `record` — nothing trains on a pad yet — and its fields are the camera's own vocabulary
where the two mean the same thing (`renderer`, `bind`, `width`, `height`, `update_period`) and the pad tier's where they
do not (`pad`, `pos`, `rot`, `pixel_size`, `ray_start_level`, `depth_clip`, and the colour network's two files `mlp` and
`reference`, which are Taccel's and are not tracked). A pad is **physics**, so a block that declares one also decides the
run's solver: any config whose sensor block declares a pad derives the coupled MJWarp + VBD manager, so `kind: tactile` is
the whole statement and a task variant is a name rather than a second place the solver is chosen
(`docs/04-hardware` §14.5, §14.6).

**What this costs, stated plainly.** A run that is handed no task config builds no camera, because there is no longer a
task class carrying one; the shipped examples state their sensors in the sheet, and `--no-camera` (§12) reaches the
sensor-free run from a sheet that does state them. A task that wants a camera of its own states it in the file — the same
edit as moving one — and a sheet with no `sensors:` block is a task whose scene is read by its controller alone.

**Deliberately not here.** A file never *builds* a sensor: it names a kind and states its fields, and a kind is
registered in Python (`deps.settings`'s rule that a file sets settings and not code is what makes a sweep's sheets
reviewable before GPU time). A kind is not a *model* input either — what a policy reads is Module 09 §12's vocabulary
(sensor, kind, group, view), and the group a camera's frames arrive in is derived here and consumed there. And a sensor
that is registered but carried by no task is not a sensor: the registry says what may be built, the task's sheet says
what this run builds, and the study's role file says what it does with it.
