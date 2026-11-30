# 01 Dependencies — package layout, tests, tools and the module interfaces

## 7. Package layout, tests and the tools

- One top-level package per module at the repository root, the eleven rows of the table in `docs/README.md`: `deps/`,
  `tasks/`, `assets/`, `hardware/`, `logger/`, `control/`, `visualization/`, `runtime/`, `policy/`, `export/`,
  `recording/`. `tests/test_module_boundaries.py` scans imports against that same list, `FRAMEWORK_MODULES`, which adds
  `tools/` beside the packages. There is no umbrella package, no root `pyproject.toml` and no `__version__`
  home, so imports resolve only with the repository root on `sys.path`: run `python -m pytest tests -q` from the root.
- `tests/deps/` holds one file per subject: `test_newton_contact.py` + `test_newton_contact_shapes.py` +
  `test_newton_contact_dimension.py` + `test_newton_contact_stiffness.py` + `test_newton_contact_wiring.py` (the
  hydroelastic callback and builder writes against a stub builder, the selection, the contact dimension and its two
  coefficients, the stiffness callbacks, and the task's own wiring — all against a stub builder and no GPU),
  `test_newton_sky.py` (the sky ball's mesh — inward winding, pinned normals, Z-up poles, equirectangular UVs —
  and what the builder is told about it, against a stub builder), `test_newton_pad.py` (the gel pads of a run: the coupled
  solver built from a task's own block, one body per pad per world in a real `ModelBuilder`, the articulation a pad stops
  colliding with, and the two kernels' arithmetic), `test_ovrtx_backend.py` + `test_ovrtx_stage.py` +
  `test_ovrtx_context.py` + `test_ovrtx_step.py` (the RTX backend: its two declarations, the render scope its one stage is
  loaded with, one context loaded with one render product per camera and which call reaches which camera's product, and
  the bounded step this tier answers itself — all read off a runtime that records rather than renders), `test_camera_frames.py`,
  `test_visual.py`,
  `test_model_conversion.py` (the suffix rule, the refusals, a real
  URDF and MJCF conversion read back for an articulation root, its bodies, joint names and texture), `test_settings.py`
  (the settings-file mechanism on classes of its own: a frozen block rebuilt rather than set, a list of mappings read as
  one block per entry, and the refusals), `test_pins.py` + `test_pin_bounds.py` + `test_pin_roots.py` +
  `test_pin_paths.py` (the
  declaration's consistency, all **135** features resolving, the `~=` bound arithmetic, the
  `Tier.STACK`/`FloorSource.STACK` name trap, the one `clone` URL, the rendering paths, and the closure walk the roots
  file proves carries every other pin, §10), `test_facts.py` (three probe levels, the two costs measured in a subprocess, capabilities earned from
  facts), `test_checks.py` + `test_checks_codes.py` + `test_checks_carriage.py` + `test_checks_paths.py` (every
  `OSL-VER` code's failure path, the verdict policy and the report contract), `test_installer.py` + `test_installer_uv.py`
  + `test_installer_runs.py` (the plan as pure data, including the uv bootstrap and the path a machine did not choose) and
  `test_session.py` (the boot sequence). A helper a split's files share is named for its family: `_checks_facts.py`,
  `_installer_scene.py` and `_pin_metadata.py` are imported by their own files and by no test module of another family.
  The rest are named for
  what they cover: `test_app.py`, `test_compat.py`, `test_newton_api.py`, `test_newton_capture.py`, `test_newton_proxy.py`,
  `test_newton_reaction.py` and `test_ovrtx_device_guard.py`. No test installs anything.
- `tools/deps.py` is the tool: **`python tools/deps.py`** checks and installs what is missing, `--check` reports only,
  `--plan` prints the commands, `--upgrade` also brings installed pins to the newest version their range allows,
  `--strict` escalates warnings, `--shallow` skips the feature probe and imports no stack module, `--dists` restricts,
  **`--renderers`** picks the rendering paths to judge and install for (default `auto`: the ones this machine has begun,
  §11), `--json PATH` writes the session, and `--roots` prints the minimal set (§10) and exits without probing. Exit
  codes:
  **`0`** nothing failed, **`1`** a failure remains, **`2`** an install was attempted and failed, **`3`** usage.
  Everything it installs goes through uv, which it installs itself when there is none.
  Before installing packages, the CLI acquires the fixed revisions in `deps/source_pins.py` through
  `deps/source_install.py` and `deps/source_archive.py`, with byte progress and a 30-second socket timeout.
  Immutable GitHub archives are checked against the declared SHA-256 before extraction. Existing trees with
  matching receipts or Git revisions are reused; populated trees are never overwritten. cuRobo's archive build
  receives the recorded distribution version through setuptools-scm's package-specific environment setting;
  the installer scopes and restores it automatically. Package build metadata is checked after acquisition.
  --plan prints source and package plans without fetching; --check performs only local checks.
  Source conflicts exit with code 1; failed downloads exit with code 2 before uv is run.
  The CLI uses a fresh interpreter for post-install verification. The previous process's imported modules and
  native libraries cannot stand in for the packages just installed. The install outcome and the new report are
  both retained in the session; a completed install with failed verification exits with code 1.
  --dists restricts installation, while the final check still covers the selected runtime.
  The CLI shows each installation step and attempt, forwards stdout and stderr as they arrive, and reports retry
  delays. In a terminal, uv draws its native progress bars in place; redirected output stays plain. POSIX uses a
  pseudo-terminal to retain stderr tails; Windows sends interactive stderr directly to the console, so that stream
  is not captured in the session. Timeout and interruption stop the installer subprocess tree; interruption exits
  with code `130`. Programmatic callers of `boot()` and `run_plan()` opt into live output through
  `on_output(stream, text)` and request terminal rendering with `interactive=True`.
- `tools/run_task.py` boots the seam before it applies the instance config: `--deps {auto,check,off}` (default `auto`),
  `--deps-strict`, `--deps-upgrade`, `--deps-vram MIB` (default: the measured estimate for the run's width) and
  `--deps-report`. The verdict is recorded in the run directory as `deps.json`; a failing one refuses the run with exit
  `1` and puts the codes in `summary.json`.
- The smoke path is a real run: `tools/run_task.py --mode smoke --controller zero --num-envs 4 --episodes 2`, about
  **116 steps/s at 4 environments**. `tools/bench_scale.py` measures the width curve: **312.8 ms** per control step at
  1024 environments against **85.6 ms** at 1, and 1024 environments allocate **8.51 GiB** of the **11.94 GiB** card.
- **Every tool is run from an example under `examples/<name>/`**: one invocation in `run.sh`, each parameter written out
  with its value, and the config it needs beside it, because runtime variation is an edit to that config and not an
  argument to the script. Writing a parameter out means writing the value the example runs at, its default included — the
  point of the invocation is that a reader can see what the run *is* without looking up what an omitted flag would have
  done. So a boolean answers **both spellings** (`--verbose`/`--no-verbose`), since otherwise the value an example does
  not want has no form to be written in; the four flags that end the tool's job rather than configure it (`--codes` and
  `--roots` in `tools/deps.py`, `--list` in `tools/run_task.py` and `tools/run_plan.py`) keep the one, because "off" is
  not a value they have. A tool with several jobs has several examples (`run_task.py` is a smoke run, a collection and
  an evaluation; `train_task.py` is ACT and `docs/09-policy` §11's Diffusion Policy), and a command whose input is a run
  names the placeholder (`runs/<task>/<run>`). `tests/test_examples.py` holds the shape, the coverage of every tool,
  that a flag an example passes is a flag its tool declares, and that every parameter the tool has a value for is
  written out.

## 8. Interfaces to the other modules

`scene_lifecycle.scene_construction` owns the stack-specific failure cleanup used by task construction
(docs/02-tasks §3). It tracks the current simulation and newly registered physics callbacks; it never disposes an
already-live simulation belonging to another environment.

- `deps/torch_runtime.py` resolves a missing Linux CUDA linear-algebra library from the installed Torch package
  when a CUDA solve reports that specific loader error. The solve stays on its original device; unrelated runtime
  errors propagate unchanged. CPU, Windows and successful native loads use Torch directly.

- 02 Tasks and 04 Hardware get the mechanism, `warp_mdp()` and the symbols above, and the **capability set**: `boot()`
  publishes it to `tasks.env.TaskEnv.available_capabilities`, which is what the spec's `requires` is checked against by
  `OSL-TASK-004`. They also hand one thing *down*: the rendering paths the backends their cameras name come from
  (`tasks.cfg.SensorsCfg.renderer_paths()`, which is `RendererSpec.path` under the task tier's own name), so a run
  installs the paths it is about to draw with and a task that names a backend this machine never chose hears which path
  is missing (§11).
- 03 Assets owns the cache root (`--root` > `$OSL_ASSETS` > `<repository root>/assets`), because `deps/assets.py` does
  not exist; the caller resolves it (`assets.cache_root()` in a run, `tools/deps.py` for a check) and hands it to
  `verify(asset_root=...)`, which judges whether it exists, has entries and can build a USD stage. It also gets the two
  model converters, called through `deps.models` and never imported by `assets/**`, and the `model.<format>` capability
  strings. `deps/converter_env.py` owns their nested uv environment and process boundary;
  `deps/converter_worker.py` performs native imports and conversion there (§13).
- 05 Logger is the specified owner of a run's `RuntimeFacts` record; `deps.json` in the run directory is written by
  `boot(run=...)` from `BootSession.to_dict()`.
- 07 Visualization gets the three `*VisualizerCfg` classes (`newton`, `rerun`, `viser`), each served by this process
  rather than an app; a selected viewer becomes a `visualizer.<name>` capability.
