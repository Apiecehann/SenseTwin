# 04 Hardware — the renderer a camera renders with

## 10. The renderers this tier names, chosen by name

A camera in this tier is a mount, a lens and **a renderer**. The renderer is upstream's own field —
``CameraCfg.renderer_cfg``, whose ``renderer_type`` selects a backend through upstream's factory
(``isaaclab.renderers.renderer``: ``{"isaac_rtx": "physx", "newton_warp": "newton", "ovrtx": "ov"}``) — and this tier
knows all three of those names and carries all three. The third, ``isaac_rtx``, is Isaac Sim's own renderer: it reads
the camera prim like ``ovrtx`` and it draws through a **running application**, so it is the one backend a run has to be
*started inside* rather than one this environment installs (§10.3, ``docs/01-dependencies`` §11).

| Name | Backend class | Given | Draws | Produces |
|---|---|---|---|---|
| ``newton_warp`` | ``isaaclab_newton.renderers.NewtonWarpRenderer`` | the mount's own **ray grid** | the tracer's light rig and per-shape paint (§9) | ``rgb``, ``depth`` |
| ``ovrtx`` | ``deps.ovrtx_renderer.MultiViewOVRTXRenderer``, over ``isaaclab_ov.renderers.OVRTXRenderer`` | the **camera prims**: a **covering pinhole** the stated lens is resampled out of (§12), and **one render product per camera in the run's one RTX context** | the USD's own materials and lights | ``rgb`` |
| ``isaac_rtx`` | ``isaaclab_physx.renderers.IsaacRtxRenderer``, inside a standalone Isaac Sim app | the **camera prims** (pinhole optics), one Replicator render product per camera | the stage's own materials and lights, **which this tier writes** (§9.1) | ``rgb``, ``depth`` |

``hardware/sensors/renderers.py`` is the registry: a name resolves to one :class:`RendererSpec` — the config the
backend is built from, the ``deps`` symbol that installs the class that draws it when this tier owns one, **how a stated
lens reaches it**, whether the tracer's appearance applies, the output kinds it can actually produce, and the dependency
path its runtime comes from. **A name is the contract and no caller branches on one**: ``camera_cfg(..., renderer=...)``
is the tier's own seam, a camera entry's ``renderer`` field is where a run states one **per camera**, and
``tasks.cfg.SensorsCfg.renderer`` is the fallback for an entry that names none — all three ending in
:func:`hardware.sensors.renderers.renderer_spec`, and ``SensorsCfg.renderer_paths()`` is what turns the set of names into
the dependency paths the seam installs before a scene is built (``docs/01-dependencies`` §11).

**``newton_warp`` is the default and ``ovrtx`` is opt-in.** The default is not a preference: it is the backend every
number in this repository was measured with, it is the one that produces depth beside colour, and it is the one whose
appearance the rest of the design is stated against.

### 10.1 What the ``ovrtx`` backend is given, and what it therefore cannot draw

- **The prim, not the rays — and what that costs a stated lens.** The Warp tracer does not generate rays: it is *handed*
  one origin and one direction per pixel, so any of the lens' eight projections renders natively (§4). ``OVRTXRenderer``
  reads the camera prim's USD optics instead, so an ``ovrtx`` view is drawn through the prim's **pinhole**. A lens the
  prim cannot state — a fisheye, a Brown-Conrady calibration, an off-centre principal point — is not refused: the prim is
  authored with the **covering pinhole** that contains the mount's whole frame and the frame is resampled into the
  mount's lens where it is read (§12). A centred, ideal pinhole *is* its own covering pinhole, so an ``ovrtx`` view that
  states no lens is drawn exactly as it was before that route existed. What the route costs is sampling and it is stated:
  the frame's centre is drawn from a region ``cover_magnification`` times smaller in area — **4.62** at 120 degrees
  across — and a lens whose covering pinhole would pass **150 degrees** is refused with both angles named rather than
  drawn from a magnified centre.
- **One AOV per render product.** ``isaaclab_ov``'s ``get_render_var_config`` resolves **exactly one** render var from
  the requested data types, so ``("rgb", "depth")`` declares ``LdrColor`` and no depth var at all: the colour plane is
  drawn and a depth buffer, if one was allocated, stays zero. This is not visible from
  ``OVRTXRenderer.supported_output_types()``, which **claims** ``DEPTH`` — so the tier's usual rule ("a kind the
  renderer does not publish is warned and dropped") cannot catch it, and ``camera_cfg`` **refuses** a depth request on
  an ``ovrtx`` view rather than recording a plane of zeros. The two conflicting declarations are pinned in
  ``tests/deps/test_ovrtx_backend.py``, and the consequence on a frame — a plane of exactly ``0.0`` m at every pixel,
  beside a colour half that renders normally — in ``tests/integration/test_renderer_backends.py``. Measured there: an
  ``ovrtx`` view renders a non-flat colour frame (**2045** distinct colours on the scene view, against the Warp
  tracer's **742** on the same step) with a depth plane that is ``0.0`` m everywhere, and the tracer's own plane has
  rays hit on **25 %** of its pixels.
- **Stage appearance.** OVRTX reads an exported USD stage. Material and lighting
  changes invalidate that export; the next frame reloads the stage, rebinds every
  camera and body, and uploads the current physical transforms. This happens when
  appearance changes, not on each physics step. The task uses the same stage
  appearance writer as the app-backed renderer (§9.1).
- **One RTX context per config, and one render product per camera in it.** ``OVRTXRenderer`` builds its render product,
  its camera binding and its exported stage for the *first* camera that initialises it — ``create_render_data``
  initialises only while ``_initialized_scene`` is false — and ``render`` reads
  ``self._render_product_paths[0]``. Upstream's render context hands one instance to every camera whose ``RendererCfg``
  compares equal (``isaaclab.renderers.render_context.RenderContext.get_renderer``), and
  :func:`hardware.sensors.renderers.renderer_cfg_for` builds configs that do compare equal — so before this tier owned
  the backend, a two-view ``ovrtx`` run had **one** render product: both views stepped through it and both wrote their
  pose into the same camera binding. Measured then: the scene view's mean was **217.26/255** alone against **223.15/255**
  beside the wrist, which is 73.74 deg across against the scene's 58.11. ``deps/ovrtx_renderer.py`` answers it by owning
  the name: it registers :class:`~deps.ovrtx_renderer.MultiViewOVRTXRenderer` for ``ovrtx`` through upstream's own
  ``Renderer.register``, and that class **is** the one ``ovrtx.Renderer`` — one RTX context, one exported stage, and one
  **render product per camera** in it, each camera's own prim binding and output buffers beside it. A product names one
  camera and no more, because a product carries one camera state (the bullet below). So the tier above — a task config, a
  tool, a recording — says ``renderer: ovrtx`` and **how many products a set of views costs is the backend's business**:
  a run that grows a third view changes nothing above this line. Measured: the two-view RTX run in
  ``tests/integration/test_renderer_backends.py`` renders both views, each from its own camera; and
  ``tests/integration/test_ovrtx_tiling.py`` compares each product's frame against the **same camera rendered in a
  context of its own**, where every product is within that file's own same-camera margin of **5.0** of 255 of its
  camera's own-context frame and at least **five times** nearer it than the other camera's, on two cameras more than
  **50** apart.
- **Why not one render *product* with the views tiled in it, which is what ovrtx offers.** A ``RenderProduct`` may name
  several cameras and RTX splits the frame into one tile per camera, in ``rel camera`` order — measured, tile 0 is the
  first camera's own render to **0.7** of 255 where the other camera's is **82.6**. But a product carries **one camera
  state**, taken from its first camera, and that state is where our two views differ. Two cameras identical except their
  near plane, solo: near = 1 unit reads **111.3**, near = 300 reads **216.2**. Tiled: ``[shallow, deep]`` gives a
  second tile **14.8** from the shallow solo and **105.0** from the deep one, and ``[deep, shallow]`` gives **0.0** and
  **105.0** the other way — every tile drawn through the first camera's clipping range. The same holds for the lens:
  ``[40 mm, 16 mm]`` gives a second tile **1.6** from the 40 mm camera's *pose* and **27.1** from the 16 mm camera's own
  render. Since the wrist view exists because its mount starts seeing at **57.4 mm** (§10.1 below) and the scene view
  starts at 5 mm, a tiled pair is either the palm filling the wrist tile or a scene drawn from 57.4 mm. The method is a
  probe scene of two cameras, each camera's solo render, and the pair — which is exactly what
  ``tests/integration/test_ovrtx_tiling.py`` builds and measures on this box's own wheel. **The cost of the route taken
  instead is one render product per camera, in the context the run has anyway**: the exported stage and the RTX context
  are the run's, and what a camera adds is a product, a prim binding and its own buffers — while the export is what waits
  for every camera, so a camera that arrives after the first frame costs the stage loaded again, one product list being
  one stage (``deps/ovrtx_renderer.py``). It also draws a two-view run at about **1.5x** the per-step cost of two
  contexts — **5.36** against **8.06** steps/s, measured on the same collection minutes apart
  (``docs/01-dependencies`` §11) — which is what buys a run that finishes at all.
- **A mount inside its parent body's own surface, and the own near plane that answers it.** The wrist mount sits inside
  the palm's shell by design (§4: every off-axis mount is inside it, and the axis mount is 50 mm behind the finger
  midpoint), so *every* ray out of that lens crosses the body it is bolted inside. A tracer is handed rays and draws
  past the shell's own faces (``enable_backface_culling``); a backend that reads the camera prim draws the shell, which
  is an unlit interior — measured, that frame is **0.00/255** with a brightest pixel of **5**. The tier's answer is not
  to take the body out of the stage: a prim hidden from the stage stops occluding as well as being drawn, so the light
  falling on everything else changes with it. It is to start seeing past it — ``CameraMount.clipping_range`` is a field
  of the **mount**, authored onto the camera prim by ``camera_cfg``, and the shipped sheet's ``wrist`` entry states
  ``clipping_range: [0.0574, 1000.0]`` m (``docs/04-hardware`` §13.1).
  Where that is, is measured, in 0.05 mm steps on the RTX backend over one seed-7 scripted episode, counting pixels
  whose three channels are all zero in the 61 frames whose gripper is open — the fingers are out of frame there, so any
  black in that window is the palm's, and the palm is rigid to the camera so that window is the whole of its story:

  | near plane [mm] | 5 | 56 | 57.0 | 57.3 | 57.35 | 57.4 | 58 | 60 |
  |---|---|---|---|---|---|---|---|---|
  | the palm's black [px/frame] | the frame is ``0.00/255`` | 21,466 | 15,118 | 10,764 | 7,022 | **0** | 0 | 0 |
  | the whole frame's black [px/frame] | — | 20,161 | 14,457 | 10,390 | 6,766 | **745** | 1,173 | 2,141 |

  The shell's far side is a *distribution* and not a plane, so the frame clears a pixel at a time and the last of it goes
  between 57.35 and 57.4 mm. That is also why the shortest plane that clears the palm is the *cheapest*: the jaws straddle
  whatever plane is chosen, so every further millimetre puts more of them behind it — the whole frame goes from **745**
  black px/frame at 57.4 mm to **2,141** at 60 mm and **50,117** at 76 mm. What is left at 57.4 mm is the jaws' alone and
  not the palm's: it appears only in the frames whose gripper is closed, and at 60 mm the same view drawn with the palm
  hidden instead of clipped reads **532,384** black px against **545,996** with the palm in the stage — a 2 % difference,
  which is the palm's whole contribution. The tracer is unaffected by any of this: its ray grid has one origin per pixel
  and a far limit, and no near one.

### 10.2 The version, and the trap in the newest one

``ovrtx`` is pinned to ``>=0.3.0,<0.4.0``. Both ends are the stack's own: the vendored ``isaaclab_ov`` 0.4.2 declares
that range in its ``ov[ovrtx]`` extra (``source/isaaclab_ov/setup.py``), so the ceiling is upstream's and the floor is
the oldest release its API needs. ``ovstage`` is **not** carried: ``isaaclab_ov`` 0.4.2 uses the renderer-owned scene
APIs, which ``ovstage`` replaces only from ovrtx 0.4.

**The newest release fails silently.** At ``ovrtx`` 0.5.0 the renderer-owned scene APIs — ``open_usd_from_string`` and
``bind_attribute`` among them — are deprecated in favour of ``ovstage``, which is populated, attached and stepped by
ordinal; the runtime says so on the run (``ovrtx_open_usd_from_string is deprecated; use
ovstage_population_open_usd_from_string and render via ovrtx_attach_ovstage / ovrtx_step_with_stage``). The ``ordinal``
argument ``step`` also grew is optional while no ovstage is attached, so the signature is not what fails: ``ovstage`` is
neither declared here nor called by ``isaaclab_ov`` 0.4.2, nothing raises, the stage opens, every product returns present
and correctly shaped, and every frame is **one flat colour** — measured on ``0.5.0.377615`` by the tier's own picture
tests (``tests/integration/test_renderer_backends.py``), which read **1** distinct colour where their floor is **8**. A
run that renders black should be checked against the pin before the scene is suspected.

### 10.3 The third backend: ``isaac_rtx`` draws inside an application

The second path to RTX is Isaac Sim itself, and its renderer is the one backend this tier *carries* without this
environment being able to *install* it. ``isaac_rtx`` is a :class:`RendererSpec` like the other two — upstream's
``isaaclab_physx.renderers.IsaacRtxRendererCfg``, reading the camera prim and drawing through the app's own RTX
pipeline — and the two things that make it different are measured rather than assumed.

**It cannot be a wheel here.** `isaaclab` declares ``isaacsim[all,extscache]==6.0.1.0``, and a
``uv pip install --dry-run`` of that bundle resolves **149** packages and uninstalls **41** of this environment's:
``torch 2.14.0+cu132`` becomes PyPI's default wheel at **2.11.0** (no CUDA device at all), ``numpy`` 2.5.3 becomes
2.3.1, and both model converters drop below the versions this framework calls. So the app is a **standalone release**
located by ``ISAACSIM_PATH`` and the pin says so (``Pin.app``, ``docs/01-dependencies`` §11).

**It is the RTX backend that fills a depth plane.** ``ovrtx`` resolves *one* render var per render product and cannot
produce depth beside colour (§10.1); ``isaac_rtx`` attaches one annotator per requested kind, so the tier publishes
``("rgb", "depth")`` for it — the tracer's own pair. Measured on the task's own play scene, one seed-7 step, one
environment, by ``tests/integration/test_isaac_rtx_render.py`` (which runs only inside the app): the **scene** view is
**2378** distinct colours at a mean of **217.29/255** with a depth plane starting at **1.4277 m**, and the **wrist**
view **2900** at **157.00/255** with a plane starting at **0.0574 m** — which is exactly the near plane the shipped
``wrist`` entry states, so the number the sheet declares is the number the app draws from. Two
views on one shared ``IsaacRtxRenderer`` are two pictures, not one picture twice.

**Three differences a run's *numbers* have to know about.** The first is the miss sentinel: this backend returns ``inf``
where the tracer returns ``0.0`` m (``IsaacRtxRendererCfg.depth_clipping_behavior`` defaults to ``"none"``), so a
depth plane from it is not the tracer's plane and an analysis that masks misses by ``== 0.0`` reads it wrong. The
second is the physics: under the app, ``libcudart`` is not available to ``isaaclab_newton`` and the CUDA-graph capture
falls back to eager execution — measured in the same run's log, ``Newton deferred CUDA graph capture failed; using eager
execution``. **The reason is a Linux soname and the scope is cameras, not this backend**, both measured inside one app:
that manager loads the CUDA runtime as ``libcudart.so.12`` and then ``libcudart.so`` and by nothing else, so on Windows
— where the library is ``cudart64_12.dll`` — the handle is ``None`` before any capture is attempted, and the
RTX-compatible *relaxed* capture that a Fabric-synced app takes returns without starting. Which app takes it is
``_clone_physics_only = "kit" not in requested and not cameras_enabled``: a ``kit`` visualizer or
``/isaaclab/cameras_enabled`` sends a run down that path and the renderer is never consulted — the same camera-less
scene run inside one app logged the fallback above with the setting left true and ``Newton CUDA graph captured (standard
Warp mode)`` with it overridden to false. So an app-hosted run of *any* backend is eager here, and since the two paths
are different physical realisations (``runtime.cfg.InstanceCfg.cuda_graph``) that is a property of the recording, not a
speed setting — while ``ovrtx``, which is not inside an app, keeps its graph with cameras built and observed: a run of
that backend over two views logs the same ``Newton CUDA graph captured (standard Warp mode)``. The third is the
throughput, and it is the one that decides how a run of this
backend is shaped: **0.69 steps/s** over **660** control steps of one environment on this box — measured by
``python tools/run_task.py --task-config examples/configs/isaac-rtx.yml --mode smoke --controller zero --num-envs 1
--episodes 1``, whose recording is 660 rows (``examples/isaac-rtx-smoke`` is the same run with the frames kept). That is
one RTX render per control step through a render product per
camera, so a run that wants a dataset from this backend is a run that wants few steps rather than many. All three are
properties of *drawing through an app* rather than of this tier, and all three are why the app-backed path is opt-in
and why the tracer stays the default.

**Two views still cost one config and one backend.** The tier's rule is unchanged: ``renderer_cfg_for`` builds equal
configs, upstream's render context hands one instance to every camera whose config compares equal, and
``IsaacRtxRenderer.create_render_data`` makes a render product *per call* — so it needs no front of this tier's, unlike
``ovrtx``, whose spec sets ``install``.

**What a machine without the app hears.** The refusal is this tier's, not an ``ImportError``'s: the backend's class
resolves in any process (the package imports its renderer lazily), so ``camera_cfg(..., renderer="isaac_rtx")`` outside
an app is refused **while the task config is built**, by name, with the variable to point at the release
(``deps.pins.application_note``, ``tests/hardware/test_renderers.py``). A run started by ``tools/run_task.py`` does not
reach that refusal: it is started again inside the app by the task config that names the backend, before the config is
built (``deps.app``).
