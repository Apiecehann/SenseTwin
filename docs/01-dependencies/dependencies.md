# 01 Dependencies — the declared dependency set and the version policy

## 9. The declared dependency set, and the version policy

`deps/pins.py` is the one place that states **what this framework needs**: **43 pins** over **137 declared features** -
**4** core (`python`, `torch`, `numpy`, `scipy`), **16** stack, **19** capability, **4** tool.

- **A pin is a distribution, the imports that prove it, a range, and a reason.** The import names are part of the record
  because presence is not metadata: an editable install whose module was deleted, and a namespace directory that imports
  nothing, both *report a distribution*.
- **A floor has an author, and the author is data.** `us` (**3**) is a feature this framework uses, named as a
  resolvable attribute so the claim is probeable: `imageio.v2` from 2.9, the 0.8 layout of cuRobo's curated public
  modules, and `zarr.create_array`/`open_group`, the 3.x API. `stack` (**21**) is a requirement the stack already
  declares, with the declaring file or distribution in the reason: `torch>=2.10`, `numpy>=2`, `pillow>=12.1.1` and
  `usd-core>=25.11,<26.0` from isaaclab's `setup.py`, `h5py>=3.16.0` and `timm>=1.0.14` from the checkout's sibling
  packages, `rerun-sdk>=0.29.0` and `pyarrow==23.0.1` from `isaaclab_visualizers[rerun]`, `scipy>=1.11.0` from
  `newton[importers]`, and `isaacsim[all,extscache]==6.0.1.0` from isaaclab's own `all` and `isaacsim` extras (§11).
  `doc` (**4**) is a requirement one of this project's own files states and no distribution does: cuRobo's CUDA kernel
  backend, and the two test runners `pytest.ini` names in its own `required_plugins`. `any` (**15**) is "no floor I can
  defend": the nine editable `isaaclab*` pins, the two model converters,
  `PyYAML`, `pytest`, and `imageio-ffmpeg`, whose floor is nothing but the binary it ships.
- **Two pins are here because a model file is not USD.** `urdf-usd-converter` and `mujoco-usd-converter` turn a
  `.urdf`/`.mjcf` into a spawnable USD layer: the *extensions* IsaacLab's `UrdfFileCfg`/`MjcfFileCfg` enable need
  `omni.kit.app`, while these two need numpy and `pxr`. They are roots, not carried pins, and without them a run works
  but cannot load that format (docs/03-assets §6).
- **Two pins are here because a rendering path is not a fact about the stack.** `isaaclab_ov[ovrtx]` + `ovrtx` are one
  path to RTX and `isaacsim` the other, and each is tagged with the path it belongs to; a machine chooses one, the
  other, or both, and the pins of a path nobody chose are not judged at all (§11). Both are still *declared* here,
  which is what lets the choice be stated once rather than in a tool — and the second declares a *version* rather than
  a package this environment installs: its `Pin.app` names the variable a standalone release is found at, because
  installing the bundle beside this stack is not possible (measured, §11).
- **"As new as possible" is bounded by the stack.** **27** pins carry a range and exactly **10** carry a ceiling:
  `newton==1.6.0` (the version this branch moved to), `mujoco~=3.12.0` and `mujoco-warp~=3.12.0` (both `newton[sim]`'s
  own), `usd-core<26.0`, `usd-exchange<3`, `pyarrow==23.0.1`, `isaacsim[all,extscache]==6.0.1.0`,
  `ovrtx>=0.3.0,<0.4.0`, `python<3.14` (usd-core ships no wheel past 3.13) and `zarr<3.2`. A ceiling is the stack's own
  pin, or one *derived* from a stack pin: `zarr`'s comes from isaaclab's `typing_extensions==4.12.2`, and
  `usd-exchange`'s from the reviewed converter runtime (§13), which runs separately from `usd-core`. **`warp-lang` carries none, on purpose**: Newton sets only a floor, `warp-lang>=1.17.0`, and the ceiling
  that used to sit here was isaaclab's own `==1.13.0`, which the Newton move knowingly overrides — so an upper bound
  would be this framework's own guess. "As new as possible" is therefore exactly **1.6.0** for `newton`, the one exact
  pin this branch chose, and whatever the newest release is for every pin with no ceiling. A test asserts that set of
  ten.
- **A Newton newer than the checkout was built for is bridged, not merely installed.** Newton 1.5 renamed
  `SolverNotifyFlags` to `ModelFlags`, and the vendored `isaaclab_newton` and `isaaclab` bind the **old** spelling at
  their own module scope — `newton_manager.py` and three event terms in `isaaclab.envs.mdp.events`. On 1.6.0 the first
  `isaaclab_newton` import of a process therefore raises `ImportError`, and `thrid-party/` is read-only, so the gap is
  closed in `deps/_compat.py`: the retired name is set on the module that used to provide it, to the object it now
  names. It is *set*, not wrapped, because the members and their values survived the rename — the two spellings are the
  same object, so a flag read through either makes the identical decision. When it runs is the whole difficulty: the
  vendored package binds these names at import, so a bridge applied afterwards has already lost, and it is applied from
  the seam's import funnels (`deps._upstream.resolve_symbol`, `deps.facts._import_stack`) rather than from `_compat`
  itself, which would make `import deps` pay a Newton import. Measured on 1.6.0: **one** of the three breaks is an
  import — `isaaclab_newton.physics.newton_manager`, `isaaclab_contrib.deformable.coupled_mjwarp_vbd_manager` and
  `isaaclab.envs.mdp.events` each import cleanly once the row is applied and none of them does before. The other two
  are reached later and are repaired in the same place: `Control.joint_target_pos`/`joint_target_vel`, which every
  articulation in every scene reads and which Newton removed in favour of `joint_target_q`/`joint_target_qd`, and the
  coupled law's reaction kernel, whose own argument list no longer matches the contact law it calls — a Warp codegen
  failure rather than an import, repaired by restating that kernel in `deps/newton_reaction.py`
  (`docs/04-hardware` §14.7 tabulates all three and says where each is repaired). A rename the bridge does not know
  about is what `tests/deps/test_newton_api.py` is for: it fails naming the symbol.
- **A ceiling can be two distributions away, and `zarr` is that case**: `isaaclab` requires
  **`typing_extensions==4.12.2`** exactly, and zarr 3.2.0 raises its own floor on that package to `>=4.13` (3.3.0 to
  `>=4.14`). Measured: installing **3.4.0** upgrades `typing_extensions` to 4.16.0 and leaves `pip check` reporting
  isaaclab unsatisfied; the closure pass says the same. The ceiling is the stack's though the *distribution* it
  constrains is not the one the stack names; the pin's reason cites `typing_extensions==4.12.2`.
- **The features are the real gate, not the numbers.** `probe()` resolves all 135 and reports the ones that did not,
  with the module and attribute that moved. A version is a proxy for "the code we call exists" — not needed where the
  code is reachable or the metadata lies.
- **Two `isaaclab*` extensions are declared for an *import*, not for a solver.** This framework's physics is Newton's
  MJWarp and nothing here selects PhysX or tactile sensing, but the vendored packages reach both on the way to
  something else. `isaaclab_assets` 0.3.5 builds a material config through `isaaclab_physx`
  (`isaaclab.sim.spawners.materials` forwards `RigidBodyMaterialCfg` to it and raises when it is absent), and the
  vendored `isaaclab`'s own `scene/interactive_scene.py` imports `isaaclab_contrib.sensors.tacsl_sensor` at module
  level. Measured: an environment built from this table without them cannot `import hardware` — nor run
  `python tools/deps.py`, whose report imports the framework — and the declared feature
  `isaaclab_experimental.envs.manager_based_env_warp` fails on `No module named 'isaaclab_contrib'` until the checkout
  is installed. Neither adds a solver: `isaaclab_physx`'s only extra is `newton` and its `install_requires` is empty.
- **And two *features* were removed for the opposite reason.** `isaaclab_tasks.utils.preset` and `PresetCfg` were
  declared and never called — `preset`/`PresetCfg` live in `isaaclab_tasks/utils/hydra.py`, which imports `hydra` and
  `omegaconf` at module level, while nothing in this repository imports `isaaclab_tasks.utils` at all (the framework's
  own `preset` is `InstanceCfg`'s physics preset, and `isaaclab_tasks`'s `setup.py` requires neither package). Measured:
  a from-scratch build failed its own check on `No module named 'hydra'`. **A feature nothing uses is a dependency
  nothing needs**, so the pin now names the launcher's runtime-compatibility rule instead — and the declaration is
  smaller for it.
- **Model converters have their own OpenUSD provider.** IsaacLab on x86 requires `usd-core>=25.11,<26`;
  its `usd-exchange` requirement applies to ARM. The two conversion libraries require `usd-exchange>=2.2.2`,
  whose wheels also own `pxr`. Both binary providers must not coexist. Conversion pins are installed and checked
  in their own environment (§13); the runtime imports only `usd-core`. The conversion environment keeps
  `usd-exchange<3` because the reviewed conversion API and output are based on its OpenUSD 25.05 bundle.
- **Test and video runners are declared.** `pytest-xdist` is required by `pytest.ini`;
  `imageio-ffmpeg` supplies the writer plugin used by every MP4 command.
- **One pin is here because a test can hang for good.** `pytest-timeout` bounds every test, and what it bounds is not
  hypothetical: a camera of the RTX path is routed by `deps/ovrtx_renderer.py` to the vendored `isaaclab_ov` backend,
  which renders through ovrtx's *synchronous* `step()` - and that is `step_async().wait().fetch()` with `wait()` called
  without a timeout, which `ovrtx/_src/renderer.py` maps to `OVRTX_TIMEOUT_INFINITE` (0xFFFFFFFFFFFFFFFF ns). An
  operation that never signals therefore parks the worker with no error and no end, and the bounded call the same
  library offers (`wait(timeout_ns=...)`, `0` to poll for readiness) is the one thing that call site does not use: no
  environment variable and no configuration reaches it. Measured before the bound, on this box: a 2-worker
  `python -m pytest tests -q` sat at **97 %** for 20 minutes with one worker at **1308 s** of CPU, **8.1 GB** RSS and
  the GPU at **97 %**, its main thread in `ovrtx/_src/bindings.py:1145 wait_op` under
  `tests/integration/test_renderer_backends.py`. `pytest.ini` names it in `required_plugins` with `timeout = 420` and
  `timeout_method = thread`, and that method is the load-bearing half: a signal handler cannot run while the main
  thread is inside a native call, while this one dumps every thread's stack and calls `os._exit(1)`. That exit skips
  the flush of its own dump, so - also measured - a run bounded by `timeout` alone dies as
  `[gw1] node down: Not properly terminated` and nothing else; `faulthandler_timeout = 300` is set **below** the bound
  because `faulthandler` writes to the raw file descriptor, and it is where the `wait_op` frames that named this stall
  came from. The bound is **2.1x** the slowest test this suite has measured (200.17 s,
  `tests/integration/test_tactile_pad.py::test_the_proxy_coupling_resolves_the_coupled_ones_own_close`, one process, at
  the tier's own attachment - the same case at the pin is 174.63 s), and the margin is as thin as that on purpose: a bound
  a stopped worker outlasts is the failure it was meant to catch, and the **600** s this started as was **3.0x** - ten
  minutes of a worker that had already stopped. The **240** s it was before this is the other failure the margin is for:
  stated against a **77.46 s** figure that is not the slowest test here, it was 1.2x the real one and failed a test that
  was merely slow under two workers sharing one GPU.
  `tests/test_suite_timeout.py` is the scan that keeps all five of those statements; §11 is the rendering path this
  belongs to.
- **IsaacLab requires the NVIDIA index even without an RTX renderer.** Its base package requires
  `omniverseclient==2.71.1.7015`, supplied by `https://pypi.nvidia.com`. All IsaacLab editable pins
  declare that extra index, so the installation plan, `--roots` and suggested remedies use the same source.
  The index does not select a renderer; `--renderers none` still installs this base dependency.
- **An editable pin is a path, not a distribution.** **10** pins point at `thrid-party/IsaacLab/source/<package>` or
  `thrid-party/curobo`: `isaaclab` on PyPI is a different package from this checkout, so an editable pin may not also
  name a PyPI target or a wheel index, and a test forbids it.
- **`curobo` is the one pin whose *declared* version is the build's rather than the source's.** The distribution is
  **`nvidia-curobo`** - the name the vendored checkout's own `pyproject.toml` states, not the import name - and it is
  **not a PyPI package**: PyPI has an unrelated 1 KB placeholder under that name (**0.1**, January 2024, another owner),
  so the pin is always an editable install and must never be installed by name. Its version is
  `dynamic = ["version"]` from `setuptools_scm`, so it is decided by the environment the build ran in. Measured on one
  clone, three ways: **uv** (build isolation, which is what installs the `setuptools_scm>=6.2` its
  `[build-system] requires` names) writes **`0.8.0.post1.dev43`**; `pip --no-build-isolation` in an environment with
  setuptools but not that plugin writes the placeholder **`0.0.0`** - which is the `nvidia_curobo-0.0.0.dist-info` this
  box had; and a `--depth 1` clone writes **`0.0.post1.dev1`**. Reinstalling through uv replaced the stale one with
  `nvidia_curobo-0.8.0.post1.dev43.dist-info`. The version *compared* is still the module's own `__version__`, which is
  derived from git at runtime and is right in all three, and a non-editable install reads the metadata anyway.
- **Source prerequisites identify a repository and a revision.** The recorded cuRobo measurement used
  `main` at **`78fd485`**, 43 commits past `v0.8.0`; this is a historical baseline, not a request to update to
  today's tip. `Pin.clone` retains the upstream URL. Missing-source messages in the plan and verifier refer to
  README.md (Source dependencies), which identifies the selected review baseline. IsaacLab's editable pins are
  package directories inside one repository. `deps/source_pins.py` records complete source revisions; the CLI
  downloads missing source archives and verifies their SHA-256 and build metadata before installing packages.
  Matching archive receipts or existing Git checkouts are reused without network access. The IsaacLab selection matches the recorded package versions;
  it does not establish the identity of the unrecorded historical Windows checkout.
- **One pin is never repaired automatically**: `mujoco`, whose two declarers cannot both be satisfied — `newton[sim]`
  asks for `~=3.12.0` and `mujoco-usd-converter 0.5.0`, one of the two model converters, asks for
  `mujoco>=3.11.0,<3.12`, so no single version is inside both ranges and whichever side a repair moved to would be a
  judgement call rather than a gap filled. Installing an *absent* package is always allowed. The **3.12.0** installed
  here is the solver's own range, so it is the converter that is left unsatisfied — which is what the closure pass
  reports and why the finding is a warning. Nothing here imports `mujoco`: the MJWarp solver reaches it through
  `mujoco-warp`, this pin's own feature probe.
- **Two passes over versions.** The first compares each pin against its declared range; the second reads every installed
  distribution's own `Requires-Dist` against what is installed - the question `pip check` asks, in-process so the
  finding carries a code and a severity. Its blind spot is that it needs no declaration: a requirement behind an extra
  is invisible.
- **The installer is `uv`, and it is the only one.** `uv` is what the stack was already *built* with - every `isaaclab*`
  is a uv editable install - so a repair no longer resolves the environment through a different resolver than built it,
  and `uv pip install --python <interpreter>` keeps what `python -m pip` was chosen for: the interpreter is named, so the
  environment that changes is the one running the framework. **uv itself is the one requirement it cannot install**, so
  when a machine has none the plan's first step is `python -m pip install uv`, printed and run like every other step; a
  plan with nothing to do installs no installer. `uv_executable()` looks on `PATH` and then beside the interpreter -
  measured, uv was installed in this box's environment and was not on the `PATH` of a shell that had not activated it.
- **Package-install remedies are uv lines, and requirements are quoted.** A remedy that breaks in the shell it was pasted
  into is worse than none: `uv pip install h5py>=3.16.0` redirects its own output into a file called `=3.16.0` on a
  POSIX shell, and `[all]` is a glob. `shell_quote()` is the one place that decides - `<>[]` or a space - and the torch
  remedy, which had been quoted by hand, is built by it too.
- **`boot()`'s trigger is the plan, not the report.** A missing optional capability is a warning - the run would work -
  and still a package the user asked for. The sequence is bounded: one repair attempt, one re-probe, and a failed
  install leaves the session reporting the facts it actually has.
- `vram_budget_mib(num_envs)` is the measurement `docs/08-runtime.md` reports - **1.35 GiB + ~7 MB per environment**:
  the estimate for **1280** environments fits this card's free memory, **1536** does not.

The machine-specific projection in `deps/install_policy.py` is shared by probing, planning and verification.
It selects `cuda-core[cu12]` with `nvidia-cuda-runtime-cu12>=12,<13`, or the CUDA 13 equivalents, from the
same driver-selected family as PyTorch. Every install step binds PyTorch packages with uv's `--torch-backend`.
A known incompatible installed build causes torch and torchvision to be resolved together; it is not accepted
merely because its version number satisfies the lower bound. Source revisions and archive hashes are declared in `deps/source_pins.py`; see README.md (Source dependencies).

The project's Newton migration also requires resolver overrides: the reviewed IsaacLab source still requests
Newton 1.2.1 and Warp 1.13.0, while this framework declares Newton 1.6.0 and Warp >=1.17.0. Every package
installation applies `deps/overrides.txt` through uv's `--overrides`; upstream files are not edited.
This permits resolution of the declared migration. The existing compatibility bridge and a real simulation
smoke run remain necessary; successful resolution alone does not prove runtime compatibility.

GitHub archives do not contain Git tags. For the fixed cuRobo revision, the installer supplies the recorded
`0.8.0.post1.dev43` version using `SETUPTOOLS_SCM_PRETEND_VERSION_FOR_NVIDIA_CUROBO` during the build.
It restores the previous setting afterwards; users do not need to export it. Existing Git checkouts continue
to derive their version from Git. Each downloaded tree has one `.osl-source.json` receipt for its revision and
archive hash; reused archive trees are not rehashed file by file. Downloads are temporary, not retained backups.

### 9.8 Optional procedural audio tools

See [offline-tools.md](offline-tools.md) for Clatter, ObjectFolder and FluidSound.
Exact optional audio source revisions and file hashes are declared in `deps/pins.py`.

### 9.9 Offline inspection plots

See [offline-tools.md](offline-tools.md) for inspection dependencies.
Exact versions for reproduction are described in §15.

### 9.10 Optional offline liquid reference

See [offline-tools.md](offline-tools.md) for the optional Blender executable
used by `tools/refine_liquid.py` (Module 02 §22.1).

The UMI-derived policy (docs/09-policy §17) declares diffusers as a capability
and probes DDIMScheduler directly. Installation preserves the running environment's
huggingface-hub version; the exact resolved package set is recorded with the run.

TensorBoard is declared as a training-monitoring tool in deps/pins_tools.py,
re-exported by deps/pins.py. The UMI trainer uses torch.utils.tensorboard to
write scalar events; tensorboard.backend.event_processing.event_accumulator
reads them for verification (docs/09-policy §17c).
