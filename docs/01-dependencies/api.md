# 01 Dependencies — state, the public API and the verifier codes

## 4. State, traps and limits

- **Implemented.** The symbol table (5) and `deps/newton_contact.py` + `deps/newton_sky.py` + `deps/newton_pad.py` (with `newton_pad_builder.py` and `newton_pad_solver.py`) (the
  three `MODEL_INIT` users); the declared set, the probe, the nine checks, the
  installer and `boot()` (§9); `tools/deps.py`, whose default is *check and install what is missing*; and the check
  every `tools/run_task.py` run makes, recorded in its directory as `deps.json`.
- **Specified and absent.** `deps/assets.py`; `tools/deps_smoke.py` (the smoke path is `tools/run_task.py --mode
  smoke`); `Capability`/`require()` as callable gates — capability strings exist and are published, but nothing
  *refuses* on one yet, because `tasks.env.TaskEnv` raises `OSL-TASK-004`; and nothing writes `RuntimeFacts` into the
  logger's own schema — the session goes to `deps.json` instead.
- Capability strings the probe emits: `newton.mjwarp`, `newton.hydroelastic`, `env.warp.manager`, `env.warp.direct`,
  `env.warp.mdp`, `sensor.contact`, `sensor.tactile`, `usd`, `cuda`, `rerun`, `curobo`, `planner.cuda`,
  `renderer.newton_warp`,
  `model.urdf` and `model.mjcf` when their converter resolves, `camera.<data type>` for the types the vision tier can
  serve, and `visualizer.<name>` for the viewers a run selected. Measured here: **16** for a collect run of the
  cube-in-plate task.
- **A model format is a capability of its converter, not of USD.** A URDF is a *source* format, so `model.urdf` and
  `model.mjcf` are earned by `features_ok("urdf-usd-converter")` and `features_ok("mujoco-usd-converter")` — the two
  converter libraries that turn a model file into a spawnable USD layer in the isolated worker (§13; docs/03-assets §6). A box without the converter
  publishes neither string, so a task that spawns a URDF is refused by its spec rather than inside its scene build.
  `tests/deps/test_facts.py` asserts this by uninstalling a converter *inside the facts*.
- **Published capabilities belong to a run.** `boot()` publishes the selected profile through `TaskEnv`;
  `deps.session.capability_scope()` restores the preceding publication on return or exception, including a run refused
  before scene creation. Nested scopes restore their caller, and opening a scope does not import the task stack.
- **A capability is earned, never spelled.** `camera.rgb` and `camera.depth` follow from two facts at once — the vision
  tier (`VISION_TIERS`) and a CUDA device, because the tracer reads Newton's model — so a box with no device publishes
  `renderer.*` and `camera.*` not at all, however many camera classes resolve.
- **The RTX runtime publishes USD plugin paths, so `pxr` has to be imported before it.** `import ovrtx` points
  `PXR_PLUGINPATH_NAME` at the USD the runtime bundles, and a process that builds a `Usd.Stage` *after* that can no
  longer find usd-core's own package resolvers. Measured both ways round in one process: `Usd.Stage.CreateInMemory()`
  fails with `Could not find plugin for package resolver Usd_UsdzResolver` when the runtime is imported first, and
  succeeds when `pxr` is — and a scene build reports it as a layer it cannot read, which is a long way from the cause.
  `deps/ovrtx_renderer.py` imports `pxr.Usd` before the runtime for exactly this reason, so the order is the seam's to
  guarantee rather than a caller's to remember (`docs/04-hardware` §10), and `tests/test_renderer_import_order.py` is the
  scan that keeps it in every other file that asks for the runtime. The package alone is not enough: measured on one
  process carrying `tests/deps/test_ovrtx_backend.py` before `tests/hardware`, **13** of those tests fail with nothing
  imported first and **6** with `pxr` alone, against **0** with `pxr.Usd`.
- **A shallow probe evaluates four of the nine codes.** `deep=False` imports no stack module, so `003` and `004` (the
  seam's own resolution) and `007`/`008` (the device and its memory) are not evaluated at all rather than reported from
  absences — a check whose fact the process does not have is **not evaluated**, never reported `OK`. A shallow probe
  evaluates only `001`, `002`, `005` and the root half of `010`; `005` needs a profile and `010` a root. The printed
  report ends with `not evaluated: ...`; `codes` and `evaluated` are separate fields in `deps.json`.
- **Two of the declared pins are judged only if the machine chose their rendering path**, and the choice is `auto` by
  default: every path with at least one pin already installed is judged and the rest are not, so `001` and `002` see
  fewer pins than the table has and an unchosen path's unsatisfied packages are not findings (§11). The report carries
  the answer — `paths.judged`, `paths.not_chosen`, and the same pair on the last printed line — because a check that
  silently skipped a whole runtime would be indistinguishable from one that passed it.
- **The deep probe initializes Warp's runtime, and the shallow one does not.** Resolving
  `isaaclab.sim.spawners.shapes.spawn_cuboid` imports an upstream chain that calls `wp.init()`, which creates a CUDA
  context and a kernel cache. Measured: after a bare `import warp`, `warp._src.context.runtime` is `None`; after
  `probe(deep=True)` it is not. The device facts come from `torch`, and the one third-party import the *shallow* probe
  makes is `packaging`, through `curobo` — the one pin whose *metadata* version is the build's, so the number that counts
  is read off the module.
- **Compatibility exceptions remain visible**: the simulation closure pass reports IsaacLab's
  `warp-lang==1.13.0` requirement against the project's newer Warp, and its missing simulation
  `usd-exchange>=2.2` requirement under the explicit provider split (§13).
  The worker validates its own installed requirements separately. Missing or broken declared runtime pins
  still fail `001`; these upstream compatibility exceptions warn, and `--strict` rejects them.
  The closure pass cannot infer selected extras from installed metadata, so Newton's `sim` requirements
  also remain explicit pins.
- **Transfer failures and timeouts are retried up to three times; dependency resolution failures stop immediately.**
  A timeout is a failed attempt rather than a traceback. A resolver reporting unsatisfiable requirements needs a
  corrected declaration or package source, so the same command is not repeated. The outcome records the attempt count;
  `RuntimeDepsCfg.attempts` controls the retry budget, and `attempts=1` means one try with no pause.
- **Every attempted installation is checked again, including partial failures.** Earlier successful steps may already
  have changed the environment. The CLI checks in a fresh interpreter so replaced native packages are read from disk,
  while retaining each step's outcome and the original report beside the current facts.
- **A known incompatible PyTorch build is repaired as a pair with torchvision.** A CPU wheel, a CUDA build below
  the declared floor, or a runtime newer than the driver's reported support that cannot initialize triggers this
  repair. A GPU failure without such evidence does not. The first step reinstalls the pair, and every step uses the
  selected uv torch backend so a later carrier cannot silently choose another wheel source. OSL-VER-011 reports
  the known mismatch; OSL-VER-007 separately checks whether the device is available.

## 5. Public API and the config mechanism

- `deps.__all__` is `UpstreamSymbol`, `available_symbols`, `resolve_symbol`, `resolve_upstream` and `warp_mdp` (which
  returns the `isaaclab_experimental.envs.mdp` module); PEP 562 `__getattr__` resolves any table name on first access,
  so `import deps` loads stdlib only.
- `resolve_symbol(name) -> (value, module)` caches on first access, raises `KeyError` for an unknown name and
  `ImportError` listing every candidate; `resolve_upstream()` reports `"<module>.<name>"`.
- The new surface is reached through its own modules: `from deps.pins import declared_pins`,
  `from deps.facts import probe, RuntimeProfile`, `from deps.checks import verify, EnvPolicy`,
  `from deps.installer import plan_install, run_plan`, `from deps.session import boot, RuntimeDepsCfg, BootSession`, and
  `from deps.ovrtx_renderer import install_ovrtx_backend` for the one thing this seam *installs into* the stack rather
  than reads out of it (`docs/04-hardware` §10).
- **The rendering paths are read out of the same table rather than kept beside it**: `declared_paths()`,
  `pins_of_path(name)`, `pins_for_paths(names)` — the one place the choice becomes a pin set, shared by `verify` and
  `plan_install` so the two cannot disagree — and `paths_from(text)`, which parses `auto`/`none`/`all`/names for the CLI
  and refuses a name the declaration does not carry. A machine's own answer is
  `deps.facts.RuntimeFacts.present_paths()`, and `RuntimeDepsCfg.renderers` is the choice a run makes; `None` on either
  means *ask the probe* (§11).
- Schemas use `isaaclab.utils.configclass.configclass`, never a bare `@dataclass`; variants use `preset(...)`, selected
  from the CLI, never `if solver == ...`; `{DIR}` expands to the declaring module's parent package. The exception is
  this module's own data - `Pin`, `Feature`, `Distribution`, `RuntimeFacts`, `RuntimeProfile`, `CheckResult`,
  `VerifyReport`, `InstallStep`, `RuntimeDepsCfg`, `BootSession` - never in a schema, and a frozen `@dataclass`.
- **A config is set from a file by one shared mechanism**, `deps/settings.py`, and it is the file half of the same
  subject: a schema is a class, and a file names the fields of one to change. `read_settings(path)` reads the YAML and
  its shape and imports no class; `settle(cls, settings, source)` returns the constructor arguments a file's settings
  are; `build(cls, settings, source, filled=...)` constructs the config and refuses any setting the class overwrote; and
  `verify(built, settings, asked, source)` is that check on its own, for a caller that assembles part of the arguments
  from somewhere the file cannot see.
- **What a file may say** is a list of settings and not a serialisation of a resolved config: a mapping is merged into
  the declared block, a list of mappings is one block per entry where the class declares a tuple of one block class, and
  an unknown key, a wrong type, a callable, a `null` on a field that declares a value and a key set twice are each
  refused with the dotted path and, where there is one, the fields that block does have. Two of a model tier's
  declarations decided the implementation: a **frozen** block (`policy.act.ACTConfig`) cannot be set field by field, so
  it is rebuilt with `dataclasses.replace`, and an entry's field the class declares no default for is typed against its
  own annotation, because the annotation is then the only statement of its type.
- **Where the class declares `None`, the annotation is the type source** - the same principle one case over, and the
  only other place a file's value would be typed by nothing. The annotation's non-`None` half decides: a mapping builds
  the one block class it names (`scene: {vase: {...}}`), and a scalar is typed against the member matching the value's
  own shape, so a `bool` reaches a field declared `RigidObjectCfg | bool | None` and a number reaches `float | None`.
  A value no member matches is refused rather than written through untyped - `vase: 3` fails at the file instead of
  becoming an integer the scene meets later - and an annotation naming **two** block classes
  (`noise: NoiseCfg | NoiseModelCfg | None`) refuses a mapping by name, because which of them a mapping would build is
  not stated. An annotation that resolves to nothing at all (`object | None`, an upstream class this cannot import)
  leaves a scalar as the file wrote it and a mapping refused, which is what both did before.
- Two callers so far, and each is its tier's half of the same mechanism: `tasks/config_file.py` (`docs/02-tasks` §6),
  where the reserved `task:` key names a registered id the registry resolves to a class, and `policy/config_file.py`
  (`docs/09-policy` §13), where the reserved `model:` key names a word `policy.registry.MODEL_CONFIGS` resolves to one.
  What a caller adds is only that resolution: the YAML, the types, the refusals and the "did it land" check are this
  module's. `tests/deps/test_settings.py` holds the mechanism on classes of this module's own, so that what is being
  tested is not one caller's config.

## 6. Verifier result codes (implemented)

- `OSL-VER-001` required distribution missing or not importable; `-002` a declared range unsatisfied, the installed
  closure inconsistent, or an undeclared environment variable in this project's namespace; `-003` resolved physics is
  not Newton; `-004` environment path is not warp-first; `-005` the vision tier is not one this framework renders.
- `OSL-VER-007` device unusable for the warp path; `-008` VRAM budget exceeded; `-010` asset root or USD stage
  unresolved; `-011` the installed `torch` is a build with no CUDA runtime on a machine that has a device.
- **The numbering has gaps, and they are not to be filled.** `006` ("Kit is required and unavailable") and `009` ("a
  second simulation app in one process") both judged Kit's one-app-per-process rule; a code is a contract, so the
  surviving numbers keep their meaning and no new check takes a retired one. `011` is the newest and it took the
  eleventh slot rather than the sixth for that reason: measured, the declaration's own plan installed `torch 2.14.0+cpu`
  on a box with an RTX 5070 and reported success, and what refuses that is a statement about a *build* — no version
  range can express it, which is why the installer replaces the wheel rather than satisfying the requirement
  (`deps.facts.RuntimeFacts.torch_without_cuda`).
- `CheckResult` carries `code`, `severity` (`OK | WARN | FAIL`), `title`, `detail`, a copy-pasteable `remedy` and
  `evidence`. **Severity policy:** a missing core or stack package is a `FAIL`, a missing optional capability is a
  `WARN`, and `strict=True` escalates every warning. A pin of a *chosen* rendering path is a stack package like any
  other and its absence is therefore a `FAIL` with the install line in the remedy; a path that was not chosen is not
  judged at all, which is a different thing from a warning (§11).
- **Two findings are warnings whatever their tier:** an installed version *newer* than the declaration allows (the
  repair is a downgrade this checker does not make on its own) and a VRAM budget that is exceeded (an estimate). `-008`
  and `-010` are the two a strict run turns into refusals.
