# 04 Hardware — the camera tier's lenses, frames and renderers

## 4. Sensors and the camera tier

- `hardware/sensors/contact.py` is the contact sensor and registers the `contact` kind: `body_contact_cfg`,
  `finger_contact_cfg`, `hand_contact_cfg` (`docs/02-tasks` §13).
- Bodies: `FINGER_BODY_EXPR = "panda_.*finger"` with `FINGER_BODIES = ("panda_leftfinger", "panda_rightfinger")` by
  literal name (Newton resolves bodies at scene build, where no regex exists); the palm is `"panda_hand"`.
- Body-level and unfiltered: `net_forces_w` is the net force on each sensing body from everything it touches, so it is
  non-zero exactly when a jaw touches something; a filter partner would tie it to a cache-owned prim path.
- Reports one `vec3f` per jaw, `(num_envs, 2)`; `gripper_contact_forces` writes the magnitudes, the two jaw channels
  of `privileged` (`docs/02-tasks` §3.5).
- Read once per control step (`update_period = 0.0`, `history_length = 0`), so a jaw reading samples a stiff contact
  rather than tracing it. Defaults: `force_threshold = None` (raw force, not a bit).
- Signal: **exactly 0 N** in mid-air, 0.07-0.65 N brushing, 77-102 N pressing; the palm is read by tools, not the MDP.
- Cannot see: the palm (hence the second body); contact points (`track_contact_points` and
  `max_contact_data_count_per_prim` are warned off); friction (`track_friction_forces` is forced `False` and
  `friction_forces_w` raises); `pose_w` and `contact_pos_w` raise `NotImplementedError`.
- **The frame transformer.** It is not started, so an end-effector pose comes from a body index, not a named frame.
- **A mount is a frame, a transform and a lens, and a run states all three** (§13 states the frame and the transform —
  ``bind``, ``frame``, the ``eye``, the point aimed at and the up hint, per entry): `camera_mounts(entries)`, which
  resolves each camera entry to a mount in the order the entries are given. Both shipped mounts are pinholes with no
  distortion and a centred principal point, which is what the reference tier declares for every camera it
  carries — not a renderer limit: the tracer is handed the lens' own rays, so any of the eight projections is a mount
  away (§4).
- **A frame is read through `hardware.sensors.camera.frame_buffer`/`frame_rgb`** (device) **and `frames_from_sensor`**
  (host: `(n, h, w, 3)` `uint8`, plus `(n, h, w)` `float32` depth in metres, or `None` when the sensor was not asked
  for it). `frame_buffer` is the one place that knows the colour output is a strided three-channel view of the RGBA
  buffer (`CameraData.allocate`:
  `wp.array(ptr=rgba.ptr, shape=(n, h, w, 3), strides=(h*w*4, w*4, 4, 1))`). Reading one **renders**: the sensors are
  lazy by upstream's design, so `sensor.data` is what makes a due camera produce a frame — what the recording relies on
  and what makes the MDP's camera term declare its stage not capturable (`docs/02-tasks` §3.5).
- **What a frame is.** `data_types` is split by `renderer.supported_output_types()`, and a kind the renderer does not
  publish is **warned and dropped, never raised** — a silent omission until a group declares it, the failure
  `OSL-VER-005` exists to catch. The Warp renderer publishes `RGBA(4,uint8)`, `RGB(3,uint8)`, `RGB_HDR(3,float32)`,
  `ALBEDO(4,uint8)`, `DEPTH(1,float32)`, `NORMALS(3,float32)` and `INSTANCE_SEGMENTATION_FAST(4,uint8)`, and no semantic
  segmentation. Measured, `("rgb", "depth")` yields buffers keyed `['rgba', 'depth', 'rgb']` at `(n, h, w, 4)`,
  `(n, h, w, 1)` and `(n, h, w, 3)`: `rgb` is a three-channel *view* of the RGBA buffer, channel axis last. A kind no
  buffer backs is the one case where the *sensor* is not at fault, so the group that declares it is refused rather than
  filled with zeros (`docs/02-tasks` §3.5).
- `depth` is **ray-hit distance** [m] and its miss sentinel is `0.0`: **25 %** of the scene camera's pixels are `0.0`
  (they look past the table into the room's open side), so a mean over depth must mask them. `depth_clipping_behavior`
  defaults to `"none"` and returns `inf`; a depth group must set `"max"`/`"zero"` or mask. A pixel no ray hit carries
  the renderer's clear colour, `SensorTiledCamera.GRAY_CLEAR_DATA` = `0xFFEEEEEE` — **238** on every channel.
- **The renderer is Newton's Warp ray tracer — the default of the two this tier carries** (`RENDERER_TYPE` =
  `"newton_warp"`; the other *carried* one is the RTX backend of §10, and §10 also names the third, uncarried). It is given **rays** (§4) and a shape BVH, built once and refit before every frame
  (`newton.geometry.build_bvh_shape`/`refit_bvh_shape`), and the camera pose is re-read every frame
  (`update_latest_camera_pose`). `render()` calls `sim.physics_manager.forward()` through `update_transforms()`, so a
  frame is of the physics just stepped. Its ray budget is `NewtonWarpRendererCfg`'s own fields — `enable_textures=True`
  (which is why a textured mesh draws as painted: Newton's `Mesh` carries `texture` + `uvs`, and a converted model
  file's texture arrives this way, docs/03-assets §6), `enable_shadows=False`, `enable_ambient_lighting=True`,
  `enable_backface_culling=True`, `max_distance=1000.0`, plus `create_default_light` and
  `colorize_instance_segmentation` — which the renderer turns into Newton's `SensorTiledCamera.RenderConfig` (whose
  `tile_width`/`tile_height` are the tile size); the cfg has **no** `render_config` attribute. The near plane is the
  prim's own clipping range and it is the **mount's** (`CameraMount.clipping_range`; §10), inert for this backend.
- **Body colour comes from Newton's per-shape colours**, which
  `isaaclab.sim.utils.newton_model_utils.replace_newton_shape_colors` fills from the USD by four rules: **no bound
  material** takes authored `primvars:displayColor`, else a neutral **18 % grey**; an **OmniPBR** material takes its
  `diffuse_color_constant`; **any other material** keeps Newton's palette colour; a `guide`-purpose prim is left alone.
  Two traps: the grey is **sRGB-encoded** into the model (0.18 → 0.4614), so a colour read back off the model is the
  sRGB form of what the USD holds; and `CuboidCfg.visual_material` is **not** a way to paint a procedural body — on this
  scene's cube the `UsdPreviewSurface` it creates is never bound (`material:binding` absent on the mesh, the geometry
  and the object), so the shape takes the no-material rule and renders grey. `deps.visual.ColouredCuboidCfg` authors the
  `displayColor` that rule reads, verified by the object's own pixels in `tests/integration/test_camera_render.py`.
- **The tracer's light is its own, and the scene's `DomeLight` is not it**, and a surface it draws is an **albedo**
  rather than a texture: §9 states both, with the measurements, and `hardware/sensors/appearance.py` is the mechanism.
- **A camera is not gated by `is_rendering`.** It sets no `rtx_sensors` setting and needs no `sim.render()`: the read
  produces the frame, so a camera declared in a run with `is_rendering False` still renders (`tools/diag_camera.py`).
  `is_rendering` gates the *visualizers* (`docs/07-visualization` §4).
- **What a frame costs.** Nothing until an image is asked for, then **0.6-0.7 ms per camera per environment per
  step**: two 480x270 views cost **22.6 ms** per control step at 16 environments and **82.4 ms** at 64, against
  **28.5** and **99.5 ms** when the scene view was 960x540 (each width in its own process).
  Halving that view's pixels bought 21 % and 17 %, not 40 %: the BVH refit and the camera-pose read span every world,
  the traced pixels do not. At the reference resolution a full two-view recording renders in **2.4 ms** per frame at
  one environment (`tools/diag_camera.py --tag ref-resolution`). Trap: a cost measured by a loop that *reads* every
  frame it times is the instrument's — `--cost-steps` reports the read as well as the render.
- `CameraMount.bind = None` means **fixed in the world**: `pose()` applies the identity frame, so the mount's own
  vectors are world values. Both misuses raise — a world mount handed a body pose, a body mount handed none. A bind is
  otherwise a prim path within one environment (`Robot/panda_hand`, `Table`), split by `bind_segments`;
  `CameraMount.frame` says whose axes the placement is in, which is §13.
- **The tier carries no camera**: every camera a run has is an entry in its task config's sensor block, and `wrist` and
  `scene` are the *names* the shipped sheet gives its two measured mounts rather than names the tier reserves
  (`docs/02-tasks` §13). An entry states its whole mount, and `camera_mounts` refuses what one leaves out, field by
  field. Which sensors a run carries, the per-entry re-lensing and the refusals are checked when the task config is
  built, not while a frame is drawn (`docs/02-tasks` §3).
- **A mount is a per-camera statement**: `camera_mounts` takes a run-wide `projection`/`fov_deg` *and* the entries, each
  of whose fields is that camera's alone — the frame it is bolted to, its placement, `width`/`height`, the Brown-Conrady
  `radial`/`tangential`, the Kannala-Brandt `polynomial`, `angular_limit_deg`, its `clipping_range` (`docs/02-tasks` §3).
  The entries are the task sheet's, or the `--camera-*` flags', and a role file states roles and not mounts
  (`docs/02-tasks` §6a); both routes end in one resolver (`hardware.sensors.camera.camera_mounts`), and the resolved lens
  is what the recording states and what `tools/video_from_recording.py` re-projects from (`docs/07-visualization` §8).
- **480 × 270 for every camera the shipped sheet states, which is the reference tier's resolution.** The reference
  (`C:\temp\ViTaForge`) declares a head and a wrist camera in `envs/_base_task.py` and again in `envs/move_cup.py`, and
  all four are 480 × 270 with `data_types=["rgb", "depth"]`. The cadence is *not* copied at all: the reference's
  `update_period = 1/120` matches its own 1/120 s step, one frame per control step, and this tier keeps that rule by
  **reading** once per control step and stating no period — a literal here is a schedule that can skip a read.
- **A stated placement is stated absolutely, and the shipped ones are §13's table.** An entry states its lens as a
  **projection and a field of view** — the focal length is solved for the angle, so the two cannot disagree — and the
  shipped pair is the reference task's own optics quoted that way: the wrist's is the reference camera's
  `focal_length = 1.6` over `horizontal_aperture = 2.4` m as **73.7398 deg** across (320 px at 480), and the scene's is
  1.8 over 2.0 m — `0.9` of the sensor width — as **58.109208 deg** across (432 px). Only the ratio is ever read
  (:attr:`CameraMount.focal_px`), which is why the pair is a provenance note and the angle is the statement. Both are
  480 × 270, and the scene view is **not the reference task's head camera**: that one has no measured mount.
- The wrist offset is measured, not chosen — the finger midpoint, the held object and the collision hull that surrounds
  every off-axis mount are §4 and `hardware/sensors/camera.py`'s own module docstring, which is where those three
  measurements are stated with the frame shares they were taken from.
- **A mount becomes a camera through `camera_cfg(mount)`**: the mount's transform is ``CameraCfg.offset``, its lens is
  the `PinholeCameraCfg` on `CameraCfg.spawn`, and its size is `width`/`height`. `camera_prim_path(mount)` is where the
  prim goes — `{ENV_REGEX_NS}/<bind>/Camera_<view>` for a bound camera, `{ENV_REGEX_NS}/Camera_<view>` for a
  world-fixed one: a camera's pose *is* its prim's parent, and the backend composes the two. A **levelled** mount is the
  one placement the prim cannot carry, and `install_level`/`level_camera` write it where the frame is read (§13).
- `camera_orientation(mount)` returns the offset quaternion in the **OpenGL** convention, which is what a USD camera
  prim is authored in and what `CameraCfg.OffsetCfg.convention="opengl"` names: `-Z` is the view direction, `+Y` the
  up hint orthogonalised against it, `+X` their cross product. A mount whose up hint is parallel to its view direction
  is **refused**: the image's roll would otherwise come from an arbitrary perpendicular.
- The tier's own numbers, which are a *recording's*: `CAMERA_DATA_TYPES = ("rgb", "depth")`,
  `CAMERA_UPDATE_PERIOD = 0.0` (no schedule — a read is of the state it is taken in; at 1/30 the float32 clock skipped
  **60 of 240** reads while the hand moved **11.7 mm** between the two states they were attached to),
  `CAMERA_CLIPPING_RANGE = (0.005, 1000.0)` m as the **default** planes — the near one is the mount's own (§10).
- `camera_cfg` names the renderer (`NewtonWarpRendererCfg`) explicitly. `CameraCfg.renderer_cfg` has a default of its
  own — `IsaacRtxRendererCfg`, the RTX backend — so a camera without one silently selects a backend this stack does not
  carry.
- `CameraCfg.update_latest_camera_pose` is set **True**. Upstream reads the pose once, at initialization, unless it is
  set — so a body-mounted camera without it renders the hand's start pose for the whole run.
- `camera_entity_name(view)` maps a **view** (``"wrist"``) to the **scene entity** its sensor is built as
  (``"camera_wrist"``), the only place that mapping exists: `bind_sensors` (Module 02) builds one entity per entry, and a
  run that records the cameras resolves the same names through it (`docs/11-recording` §4). Reading the wrong view's
  sensor is silent — every view returns a frame of the right shape.
- **A mount's lens is a whole lens** (`hardware/sensors/lens.py`): the **projection mode**, the focal length over the
  sensor width, the principal point, the distortion, and an optional angular limit — `CameraMount.lens`, which the
  mount's `width`, `height`, `focal_length`, `horizontal_aperture`, `focal_px` and `horizontal_fov_deg` are read off.
- `LensModel` implements **eight projections** in closed form, each with its inverse, as a map from an angle to a
  radius ``r = f m(theta)``: `perspective` (`tan`), `fisheye_equidistant` (`theta`), `fisheye_equisolid`
  (`2 sin(theta/2)`, equal-area), `fisheye_stereographic` (`2 tan(theta/2)`, conformal), `fisheye_orthographic`
  (`sin`, the only one whose map stops at 180 deg) — and the two that put an angle on each axis instead,
  `panoramic` (equirectangular: ``u = f lon``, ``v = -f lat``; ``f = width / 2 pi`` for a full turn) and
  `cylindrical` (the same longitude with the vertical a `tan` of the latitude) — plus `orthographic`, which is the one
  mode that is not a map from a *direction*: it maps lateral metres onto pixels with no perspective divide, so it has a
  width in metres (`orthographic_extent_m`) and **no field of view at all**.
- **The field of view is derived, not stored.** `fov_deg(axis)` inverts the mode's own map at half the sensor's extent,
  so a fisheye's diagonal is not the hypotenuse of its two fields of view, and `LensModel.from_fov(mode, fov, ...)` solves
  for the focal length — so a lens quoted by its field of view cannot state one its optics disagree with.
- **Distortion is where a calibration writes it**: Brown-Conrady radial and tangential in OpenCV's order
  (``k1, k2, k3``, ``p1, p2``), applied to the ideal image point as `projectPoints` is, and the Kannala-Brandt
  polynomial on the *angle* (``fisheyeKannalaBrandtK3``; with the equidistant mode it *is* the Kannala-Brandt model).
  One radial model per lens: radial coefficients beside a polynomial are refused. Both live on the five image-plane
  modes and are refused on a panorama or an orthographic lens, which have no planar radius to act on.
- The distortion inverse is **Newton's method on the model**: the fixed-point iteration a calibration library
  documents needs 44 passes for ``k=(-0.28, 0.07)``, ``p=(0.02, -0.02)`` at a radius of 0.9 and does not converge at
  all for ``k=(0.3, 0.2)`` past 1.5, where Newton is at machine precision; the round trips are pinned in
  `tests/hardware/test_lens_distortion.py`. `unproject` verifies the residual, so a pixel whose inverse did not
  converge is reported outside the lens, not returned as a wrong ray.
- A ray exactly on the optical axis **behind** the camera is a radial map's branch point there (the azimuth is
  undefined; an equidistant fisheye's radius is ``pi f``): reported outside the lens, which is what makes a rasteriser
  drop a triangle that straddles it.
- **A lens reaches a renderer as a ray grid, or as a resample.** Newton's Warp ray tracer does not generate rays:
  `SensorTiledCamera.update`/`RenderContext.render` take a `camera_rays` array — one origin and one direction per pixel,
  in the camera's own frame; `compute_pinhole_camera_rays` is a convenience the caller may ignore. Isaac Lab's Newton
  backend calls it once per camera, from `intrinsics[:, 1, 1]`, and caches it behind `if self.camera_rays is None`. Every
  one of the eight projections therefore renders **natively**: `hardware/sensors/rays.py` builds the grid from the same
  `unproject` the framework projects with, `camera.install_lens` hands it to the live render data, and `MoveCupEnv`
  installs it before anything renders. A backend that reads the camera prim instead is given a covering pinhole and the
  frame is moved into the mount's lens where it is read (`camera.install_resample`, §12). A perspective, centred,
  undistorted lens reproduces Newton's own generator to float32 rounding — worst pixel **1.192e-07** (one ULP), mean
  **9.4e-09** (`tests/hardware/test_rays.py`) — pinning the frame convention: pixel centre, `x` right, `y` up, optical
  `+z` forward becoming the tracer's `-z` backward.
- **A frame the lens has no ray for is drawn, with those pixels black.** A fisheye's image circle can be smaller than
  the sensor and an orthographic fisheye's map stops at a quarter turn; `LensModel.unproject` answers such a pixel with
  the domain's edge, so the ray grid would repeat one ray across that region — a picture that is mostly right. The
  tracer cannot be told to shoot nothing, so the pixels are masked instead, **where a frame lives** rather than where it
  is copied: `frame_buffer` zeroes the colour of every pixel the grid has no ray for (one kernel per read) and
  `frames_from_sensor` zeroes the same pixels of the depth plane, whose miss sentinel is already 0.0 [m] — so every
  reader, the MDP's own kernel included, sees the same frame. A lens that covers every pixel allocates no mask and
  launches nothing. `rays.limitation` names the count, the share and the focal length that would put the whole frame
  inside, and a run prints that sentence for every view it carries (`tools/run_task.py`): a frame that is a third black
  is said out loud rather than discovered in a video. Measured, a 180-degree orthographic fisheye on this tier's 480x270
  sensor leaves **7204 of 129600 pixels (5.56 %)** black, the four corners outside a disc the width of the frame
  (`tests/hardware/test_camera_tier_readers.py`). Measured at 480x270 with a centred principal point, the shortest focal length
  whose whole frame is inside the projection is **87.43 px** for an equidistant fisheye (314.54 degrees across),
  **137.34 px** for an equisolid one and **274.68 px** for an orthographic one; at f = 120 px the first is inside, the
  second **5.56 %** outside and the third **65.09 %**. A pinhole, a panorama and a cylinder never fall outside at any
  focal length.
- Measured on the shipped scene (`tools/diag_camera.py`): both mounts render at the control rate, the sensor's pose
  **0.000 mm / 0.000 mrad** from the mount's placement at rest, and the wrist centre ray hits the carried object's top
  face at **0.0688 m**. The wrist view holds **30** distinct colours with **0.0000** of its frame at the clear colour,
  the scene view **777** with **0.7502** (it looks out of the room's open side). The scene camera's centre ray hits the
  table at **2.06179 m** once the cup is moved off it, against the **2.066 m** its aim implies: the 4 mm is the centre
  pixel half a pixel off the optical axis — 0.066 degrees at 480 px with a 432 px focal, 4 mm of depth at 2 m — not a
  pose error, since the same ray at 960 px read 2.0639 m, half a pixel the other way.
- The camera **tracks its parent**: the wrist sensor's pose error against the live hand stays **0.000 mm** through the
  carry and peaks at **2.816 mm** during the fastest phase — a camera whose pose is read once at initialization (the
  `update_latest_camera_pose` default) reads **15 mm** out at the start pose and metres once the arm has moved.
- Re-lensed run (a 200-degree horizontal equidistant fisheye, both views, 660 steps of the
  scripted cycle, drawn by `env.step`): **76.86 %** of the wrist frame looks further from the axis than any ray the
  pinhole sent, the tracer filling **53.21 %** of that region with geometry against the renderer's background (the
  scene view's **85.25 %** is entirely background). Comparing the two: the traced frames and the same run's pinhole
  frames re-projected at the same physics state agree to **0.363** of 255 (wrist) and **0.960** (scene) inside the
  pinhole's cone, while outside it the re-projection is at its fill on **1.0000** of the pixels against geometry on
  **0.5326** (wrist). Taking the target pixel's ray from its *corner* rather than `LensModel.pixel_centres`
  (`visualization/reproject.py`) leaves the agreement at **0.658** and **2.371**.
