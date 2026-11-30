# 01 Dependencies — the rendering paths, and what a machine chooses to install

## 11. Two paths to RTX, one of them chosen

Two of the declared pins are not things every machine has. They are the **runtime of a rendering backend** — one is
Omniverse RTX as a library, the other is Isaac Sim itself — and which one a machine has is a choice rather than a fact
about the stack, so each is tagged with the **path** it belongs to (`Pin.path`) and a path nobody chose is not judged.

| Path | Pins | What it is | Renderer it serves |
| --- | --- | --- | --- |
| `ovrtx` | `isaaclab_ov[ovrtx]`, `ovrtx>=0.3.0,<0.4.0` | Omniverse RTX, no app in the path | `ovrtx` |
| `isaac_sim` | `isaacsim==6.0.1.0`, as a **standalone release** named by `ISAACSIM_PATH` | Isaac Sim, the app itself | `isaac_rtx` |

An appearance can author the positive integer `osl:rtx:transmissionBounces`
on `/World`. `deps/ovrtx_renderer.py` forwards this to each path-traced product's
`omni:rtx:rtpt:maxSpecularAndTransmissionBounces`, allowing rays to cross
multiple solid glass walls. With no authored value, the upstream product
settings are unchanged; minimal-mode products ignore this optical setting.
`tests/deps/test_ovrtx_stage.py` checks both paths. Camera and light settings
remain those of the scene (Module 04 §10).

- **The rule is one sentence: a path nobody chose contributes no failure, no step and no finding.** Its pins are not in
  the judged set (`pins_for_paths`), so an unsatisfied package there is not reported as missing — which is the whole
  point of the pair. They are alternatives and not layers, and neither is cheap: `ovrtx`'s own PyPI artefact is a 23 kB
  sdist whose build fetches a **1.2-2.0 GB** platform wheel (`win_amd64` among them) from `https://pypi.nvidia.com/`,
  and Isaac Sim is a 17.7 GB release directory. Both are why the path is opt-in.
- **`auto` is the default and it asks the machine.** :func:`deps.facts.RuntimeFacts.present_paths` returns every path
  with **at least one** of its pins already present, so a machine that has never installed either is judged on neither
  and a *half*-installed path is judged — which is what keeps a broken `ovrtx` a finding while silence about Isaac Sim
  stays silence. On this box that is `('ovrtx',)`: `isaaclab_ov` and `ovrtx` are installed and `isaacsim` is not
  (`tests/deps/test_facts.py`).
- **The choice is one flag, and every entry point takes it by name.** `python tools/deps.py --renderers ovrtx` judges
  that path and installs what it lacks; `--renderers isaac_sim`, `--renderers ovrtx,isaac_sim`, `--renderers none` and
  `--renderers all` are the rest of the vocabulary, and `--renderers auto` is the default above. `paths_from` is what
  parses it, and a name the declaration does not carry is refused there — a usage error, because it is a mistake in the
  invocation rather than a finding about the machine. `RuntimeDepsCfg.renderers` is the same choice for a run, so
  `boot()` judges and repairs exactly what the tool would.
- **A run states its paths through its cameras' renderers.** `tasks.cfg.SensorsCfg.renderer_paths()` is the word that
  joins the two halves — a task that names `renderer: ovrtx` needs the `ovrtx` path, and `tools/run_task.py` hands that
  to `boot()` *before* a scene is built, so `--deps auto` installs the runtime the run is about to draw with. It is
  **every distinct path the run's cameras draw with**, because a camera entry names its own backend
  (`docs/02-tasks` §13): a block whose entries name two backends is judged and repaired for both. A run drawing with
  the Warp tracer alone names no path, which leaves the answer to the machine: its runtime rides with the stack, so there
  is nothing for the machine to choose. The mirror is that a carried backend can still be missing — `renderer_cfg_for`
  refuses it with the path named rather than letting `No module named 'isaaclab_ov'` arrive from inside `deps`.
- **The report says which paths it judged.** The printed report ends with `rendering paths judged: ovrtx; not chosen:
  isaac_sim`, the plan's header carries the same pair, and `deps.json` has `paths.judged`, `paths.not_chosen` and
  `paths_not_chosen`. Silence about a whole rendering path would be the one thing a reader could not reconstruct, and
  the answer is one flag away.
- **The app is a release, not a wheel, and the measurement is why.** `isaaclab` declares
  `isaacsim[all,extscache]==6.0.1.0` — that version is the stack's and is what `Pin.specifier` records — but installing
  that bundle *beside this stack* is not possible, so this declaration does not install it. Measured with
  `uv pip install --dry-run`: the requirement resolves **149** packages and would uninstall **41** of this
  environment's, replacing `torch 2.14.0+cu132` with PyPI's default wheel at **2.11.0** — a build that sees no CUDA
  device at all — and dropping `numpy`, `scipy`, `mujoco-usd-converter` and `urdf-usd-converter` below what this
  framework calls. So the pin sets `Pin.app`: its runtime is a **standalone release** located by `ISAACSIM_PATH`
  (upstream Isaac Lab's own variable), present when that directory is there *or* when the distribution is, and its
  version is the release's own `VERSION` file — read verbatim and compared against the declared range, which is how a
  release newer than the stack declares is reported as a warning rather than silently accepted
  (`deps.app`, `tests/deps/test_app.py`). No command installs it: the plan skips it by name
  (`deps.pins.application_note`), and `--roots` prints that route where it prints a requirement for every other root.
- **A run that names the app-backed renderer restarts itself inside the app.** Two facts force it, and both are Kit's:
  the stack has to be imported *after* an application exists, and the application's kernel can only be bootstrapped by
  the release's *own* interpreter — which is the same CPython minor version this environment's wheels are built for, so
  the restart hands the child the release's launch environment (`CARB_APP_PATH`, `ISAAC_PATH`, `EXP_PATH`, the
  release's `site/`) with this environment's `site-packages` beside it. `deps.app` owns both halves and
  `tools/run_task.py` is where they are called: `ensure` on the run's own rendering paths — the same statement its
  renderers are built from, since a run says `renderer: isaac_rtx` rather than naming a path — and `host_run` at the top
  of the module, before the stack is imported. The scan that decides reads **every scope a file can state a backend in**,
  the block's `sensors.renderer` and each camera entry's own, so a run whose *second* camera is the app-backed one is
  hosted too (`deps.app.named_renderers`, `docs/02-tasks` §13). Measured on this box: Kit is up **122.6 s** on a cold
  cache and **5.9 s** warm, and the carrier is committed rather than described — `examples/isaac-rtx-smoke/run.sh`, whose
  `--task-config examples/configs/isaac-rtx.yml` states `sensors: {renderer: isaac_rtx}`, which is where a run says
  which backend it draws with. Measured by running it: **18.1 min** wall for the whole invocation, and a recording of
  **1,320** frames of environment 0 — one wrist and one scene JPEG per control step, **25.05 MB** — which
  `examples/video-from-recording` turns into one video per view. `is_rendering` is true, and here that is the
  *camera's* doing rather than a viewer's: an `isaac_rtx` sensor sets `/isaaclab/render/rtx_sensors`, which is one term
  of the disjunction `SimulationContext.is_rendering` is.
- **The host states the two loop settings an app-hosted run is measured with rather than inheriting them.** `launch`
  starts the application with `deps.app.KIT_ARGS` — the main run loop's rate limit off, and DLSS in its performance mode
  — and both are values the release's own Isaac Lab experience files already set, so no measurement moves; what the
  statement buys is that neither is a third party's default. The first is a limiter that serves a fixed number of loop
  updates a second and so binds only a loop whose iteration is shorter than a tick, which the backend that pumps the loop
  once per control step is not (`docs/04-hardware` §10.3 measures that run at **0.69 steps/s**); the second is the mode
  every frame this framework records is drawn through. `AppLauncher` hands the request to Kit's own command line
  verbatim (`_resolve_kit_args`) and `tests/deps/test_app.py` pins it, so a release that changed either default is a
  failing test rather than a slower run.
- **The third renderer is carried, and its runtime is an application rather than a wheel.** `hardware.sensors.renderers`
  holds all three names with an implementation behind each, and `deps.facts.RENDERER_PINS` holds all three too — but
  this one's *capability* is published only where the app is **running**: the config class resolves on any machine that
  has the release and draws on none of them until a process is inside it, so a capability granted on the pin alone
  would be a task's `requires` told yes and then refused at config build (`docs/04-hardware` §10).
- **What a task asks for and what a machine installed are the same word.** A run states `sensors: {renderer: ovrtx}`;
  the spec's `path` is what says the runtime for that backend is the `ovrtx` path, and `tests/hardware/test_renderers.py`
  holds the tier's paths and the declaration's equal, so a backend added without a path — or a path added with no
  backend — fails there rather than being offered and never installing.
- **An unchosen path costs the suite that backend's own tests and nothing else.** A test that *builds* an optional
  backend's config asks for its wheel at the moment the wheel is needed (`tests/hardware/test_renderers.py`,
  `tests/tasks/test_renderer_config.py`), never for the whole file: a machine that chose neither path still runs the
  registry, both refusals, the data-type refusals and `renderer_paths()` — the facts a Warp-only machine has to get
  right — and only the tests that are *about* an RTX backend skip or return early there, as that machine's choice rather
  than as a failure. `tests/test_optional_path_skips.py` is the scan that keeps it so: it reads the import names off the
  declared paths and refuses a module-level `pytest.importorskip` on one, with the two files excepted whose every test
  is about that backend. (An application pin carries no import name — its proof is the release directory — so what
  guards the third backend's tests is `deps.app.app_running` asked inside each test.) The path's blast radius reaches
  the pins, the plan and the report, and it stops there.
- **The first path's render waits for ever, and what it waits on is its own material database.** `ovrtx`'s
  `Renderer.step()` is documented as synchronous and is implemented as `step_async().wait().fetch()` with `wait()` called
  without a timeout, which `ovrtx/_src/renderer.py` maps to `OVRTX_TIMEOUT_INFINITE` - 0xFFFFFFFFFFFFFFFF ns - and the
  vendored `isaaclab_ov` backend calls exactly that. The bounded call the same library offers (`wait(timeout_ns=...)`,
  `0` to poll for readiness, and `query_status()`) is the one thing that call site does not use, and it is what names the
  stage such a render is stuck in: polling the operation of a two-view RTX scene every 5 s, its own status stays
  `PENDING`, its `progress` stays **0.0**, and its one counter stays **`Materials = 0/6`** - the render is waiting for
  six MDL materials and not one has loaded. The same scene, built the same way, completes in about **14 s** when the
  race is not lost, so a frozen counter is a stall rather than a slow compile. Method:
  `tests/integration/test_renderer_backends.py`'s own `_render` called with a two-view `SensorsCfg` at
  `renderer=ovrtx`, with `ovrtx`'s `Renderer.step` replaced by a bounded `step_async()`/`query_status()` loop.
- **A stalled process looks busy rather than blocked, and the shape that reached it was a second live context.** Measured
  while one waited: about **5** cores of CPU with the GPU at **95 %** for the four minutes an experimental bound allowed,
  the main thread in `ovrtx/_src/bindings.py:1145 wait_op`, and the renderer's own log with no line after the last one -
  or, in one captured process, after `[Fatal] [omni.rtx] Out of resource descriptors!`.
  Until this tier's shared context, `deps/ovrtx_renderer.py` gave **each camera its own RTX context** - because a render
  product carries one camera state and the wrist mount's near plane is not the scene camera's (`docs/04-hardware` §10) -
  so a two-view scene held **two** live contexts, each with its own copy of the exported stage, and both loaded their
  materials into one process-wide database. Measured then: a **one**-view scene built **eight** times in one process -
  eight contexts, one live at a time - completed every build with a step of **0.21-0.66 s**, while the two-view scene, as
  the first thing a process draws, stalled in **3** of **4** runs.
- **One context with a product per camera is the shape that does not reach it.** The same file now loads one stage with
  one render product per camera in the one context a config is (`docs/04-hardware` §10), so a two-view run is **one** live
  context. Measured on the same two-view test, one process per run on this box: **13** of **13** runs completed, each in
  **26.6-27.7 s**, against **1** of **4** completions while two contexts were live. Measured on the collection below,
  same command: **5** of **5** completed, against **2** of **4**. It is a race and these are small samples, so that is a
  rate rather than a proof - and the bound below is what makes losing it survivable either way.
- **What the shared context costs is throughput, and it is per step.** Measured minutes apart on the same command and
  box: a two-view collection steps at **5.36** steps/s with one context (254 steps in **47.3-47.4 s**, twice) against
  **8.06** with two (254 steps in **31.5 s**) - about **1.5x** per step, because the two products are drawn through one
  scene and one runtime instead of two of each. What is bought with it is a run that finishes at all: the two-context
  shape lost **2** of those same **4** collections to the stall above.
- **A run met that shape too, whatever the suite does.** Of **three**
  collections through `examples/configs/ovrtx.yml` - the one sheet selecting this backend - with the identical command
  (`python tools/run_task.py --task-config examples/configs/ovrtx.yml --mode collect --controller scripted --num-envs 1
  --episodes 1 --video`), one stopped with the probe's signature: its run directory grew by **0** bytes over a **60 s**
  window while the process burned **274** s of CPU with the GPU at **95 %**. The other two finished: about **32** s of
  stepping each, a recording of **508** frames of environment 0, `success=True`, exit 0. A process carrying the whole
  suite is the worst case: before the bound existed, a 2-worker `python -m pytest tests -q` sat at **97 %** for 20
  minutes with one worker at **1308 s** of CPU and **8.1 GB** RSS, its main thread in `wait_op` under
  `tests/integration/test_renderer_backends.py`.
- **The renderer's wait is bounded by the tier, and a whole test is bounded by the suite.** `deps/ovrtx_renderer.py`
  stands its own `_BoundedStep` where that context's own ovrtx renderer stands, answers every call but `step`, and
  bounds that one at `STEP_BUDGET_S` - **72** s, three times the round it bounds - while polling its counters: a camera
  whose product has stopped raises a `RuntimeError` naming the camera, those counters and the runtime's own last fatal
  line, so a **run** that draws with this path is bounded too. **A retry is not an answer, so there is none**: measured,
  a second step enqueued after one had stalled for **60** s had not returned when the probe was stopped **80** s later,
  where a step that is going to complete takes **0.2-1.3** s end to end - and that enqueue is the one call of the chain
  no budget covers, so a context whose step has stalled is never enqueued to again and answers with the same error.
  `pytest.ini` also bounds a whole test (`timeout = 420`,
  `timeout_method = thread`, and `faulthandler_timeout = 300` below both, `docs/01-dependencies` §9,
  `tests/test_suite_timeout.py`), which is what turns a stall outside a step - in a scene build, say - into a bounded
  crash carrying the stuck stack. A stalled run's renderer log is still the machine's, though: `log_file_path` defaults
  to `<system temp>/ovrtx_renderer.log`, **one file per machine, rewritten by every process that starts**.
- **`CUDA_DEVICE_MAX_CONNECTIONS=1` does not prevent this one.** NVIDIA documents the variable as the workaround for a
  CUDA stream wait that starves concurrent graphics work, on Linux, and as a *scheduling* cost rather than a stall.
  Measured with it set before the first CUDA context, on the two-view probe above: **2** of **2** runs stalled, against
  **1** of **2** without it, and the whole `tests/hardware` + `tests/integration/test_renderer_backends.py` set passed
  once with it and once without. It is not the fix here.
- **The teardown has the same cause, and what the device may not have is a context appearing or disappearing inside a
  peer's use of it.** `ovrtx_destroy_renderer` never returned under `tests/integration/test_ovrtx_tiling.py` - the stack
  the suite's own bound captured - and the same call is where the runtime *faults*. Measured by running **two** processes
  at once, each cycling **40** contexts of the wheel's own test scene (two cameras in one 1024x512 product): without a
  window, **12** of **18** processes finished, the rest dying with `STATUS_HEAP_CORRUPTION` (0xC0000374) or an access
  violation (0xC0000005) whose own crash metadata names `shutdownRTX`, both after `[Error] [omni.rtx] Trying to copy from
  an upload buffer for an uninitialized sync scope`. It is the *window* and not two contexts: two processes each
  **holding** a context and rendering beside each other ran **1441** and **1447** steps each, twice, and **80** contexts
  created and destroyed one process at a time finished with both processes green. So `deps/ovrtx_renderer.device_guard`
  holds one window per machine - taken across a context's creation and its first frame, and again across its teardown -
  and the same **18** processes finished **18** of **18** with it. Being the tier's window, it covers every process that
  builds a context rather than the tests that carry a marker, and two runs may still hold contexts at once;
  `tests/deps/test_ovrtx_device_guard.py` pins the window, its bounds and the places the tier takes it (`pytest.ini`
  states the same finding).

Native teardown is explicit while the device guard is held. Output handles,
traceback frames and reference cycles can retain the Python wrapper after its
last local name is deleted. The compatibility helper calls public destroy()
when available, or the older wheel's idempotent finalizer otherwise. The wrapper
may remain referenced, but its native handle has been released.
The tiling probe checks normal, mapping-error and cyclic-reference paths;
tests/deps/test_ovrtx_context.py also checks that the last camera destroys the
shared native context while a surviving camera retains it.
