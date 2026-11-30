# 01 Dependencies — where the module sits, the runtime it targets, determinism and device

## 1. Where this module sits

- Rule: no file outside `deps/**` may import `isaaclab`, `isaaclab_*`, `newton`, `omni` or `pxr`; `curobo` follows it,
  and `hardware/planning/curobo_planner.py` reaches it through `deps`.
- Trap: `python tools/<tool>.py` puts `tools/` first on `sys.path`, where `tools/deps.py` — the *command* — shadows the
  `deps` package, and `import deps` fails with `'deps' is not a package`. A tool that imports any framework module
  inserts the repository root first (`sys.path.insert(0, str(Path(__file__).resolve().parents[1]))`), so its imports
  carry `# noqa: E402`; `python -m tools.<tool>` is the other way that works.
- `warp` carve-out: only where a file is authored in warp, `tasks/mdp/**`, the task environment (`tasks/env.py`, `tasks/env_state.py`, `tasks/env_channels.py`) and `tasks/move_cup/env.py`; `torch` and
  `numpy` are not covered, being the interchange types for `tasks/`, `runtime/`, `logger/`, `control/`, `policy/` and
  `export/`.
- A third-party library is imported **inside the function that needs it** when it is a *resource* rather than a
  vocabulary: `h5py` and `pyarrow` in the export writers and readers, and `torchvision`/`timm` in the encoder tier
  (`policy/encoders_blocks.py`). Rule: the state-only tiers - `export` with no format installed, ACT with no image encoder -
  import only `torch`/`numpy`. Measured: `import policy` loads neither `torchvision` nor `timm`.
- `deps/` is a package of small modules and one lazy surface: `_upstream.py` (the lazy table), `pins.py` (the
  declaration's face — its vocabulary, the readers and the `_PINS` table they read, §9 — over the table itself, which is
  stated by subject in `pin_base.py`, `pin_cuda.py`, `pin_arguments.py`, `pins_core.py`, `pins_stack.py`,
  `pins_capabilities.py` and `pins_tools.py`), `facts.py` (the probe, with `facts_model.py`, `facts_capabilities.py` and
  `facts_probe.py`), `checks.py` (the eight `OSL-VER` checks),
  `installer.py` (the repair), `session.py`
  (`boot()`/`BootSession`), plus `frames.py`, `visual.py`, `newton_contact.py`, `newton_sky.py`, `newton_pad.py` (with `newton_pad_builder.py` and `newton_pad_solver.py`),
  `ovrtx_renderer.py` (with `ovrtx_context.py`, `ovrtx_stage.py` and `ovrtx_step.py`) and `__init__.py` (PEP
  562 surface). Measured: **89** symbols (`deps.available_symbols()`), **0** unresolved; **41** pins over **135**
  declared features (`deps.pins.declared_features()`).
- `FrameTransformerCfg` is the one symbol from the stable package (`isaaclab.sensors`): `isaaclab_newton` exports the
  class but no cfg. No direction test exists (`tests/test_dependency_direction.py` is absent); grep holds the rule
  except a `TYPE_CHECKING`-only `isaaclab.assets.articulation` annotation in `tasks/mdp/actions.py`.

## 2. The runtime we target (decided, not configurable)

- **Physics: Newton only**, solver **MJWarp** (`isaaclab_newton.physics.NewtonMJWarpManager`). Upstream defaults to
  PhysX: `SimulationContext` uses `PhysxCfg()` unless the task names `physics=newton_mjwarp`.
- **Environment path: warp-first only**: `isaaclab_experimental` `ManagerBasedEnvWarp`, `ManagerBasedRLEnvWarp` and
  `DirectRLEnvWarp`, never the stable torch/manager envs. It captures in CUDA graphs and is Python-free, which commits
  us to Newton `class_type`s, `env_mask` resets and pre-allocated buffers and excludes the RTX camera path upstream
  pairs with PhysX. Measured: 0 of 21 live scene components come from the stable package (`tools/diag_frontend.py`,
  exit 0).
- Trap: the experimental package reuses stable *config* classes and duplicates manager *term* classes, so one name can
  come from either; the seam resolves by candidate order, warp-first module first.
- **Rendering: three backends, all three carried, and one of them is the default.** `RENDERER_TYPE` is
  `newton_warp`
  (`isaaclab_newton.renderers.NewtonWarpRendererCfg`) — the backend every number here was measured with, the one *handed*
  each mount's rays, and the one that produces depth beside colour. The second is `ovrtx`
  (`isaaclab_ov.renderers.OVRTXRendererCfg`): Omniverse RTX, opt-in, reading the camera prim and producing colour alone.
  The third is **`isaac_rtx`** (`isaaclab_physx.renderers.IsaacRtxRendererCfg`), which draws through the second of the
  two **rendering paths** a machine chooses (§11) — a standalone Isaac Sim release rather than a wheel — and which,
  unlike `ovrtx`, fills a depth plane beside its colour. All three are keys of `RENDERER_PINS`, so each capability is
  **earned** rather than spelled by a config, and the third's gate is the *process*: its class resolves wherever the
  release is and it draws only inside a running application (`deps.app`), so `renderer.isaac_rtx` is published where
  the app is running and nowhere else (`docs/04-hardware` §10). Beside the renderers are **three viewers that are not
  renderers** (`docs/07-visualization` §2).
- **The vision ladder is three rungs, and `VISION_TIERS` is the only place it is stated**: `state` (`()`), `rgb`
  (`rgb`) and `rgbd` (`rgb`, `depth`). Both the capability set and `OSL-VER-005` read that one table;
  `hardware.sensors.camera.CAMERA_DATA_TYPES` is asserted equal to the `rgbd` rung. There is no `rgbd-segmentation`
  rung: the Warp tracer publishes an instance-id buffer and no **semantic** segmentation — the renderer that published
  one needed Kit. A run that asks for it is refused by name (`005`).
- The camera symbols the seam resolves (`docs/04-hardware` §4, §10): `CameraCfg`, `PinholeCameraCfg` and the two
  renderer configs, `NewtonWarpRendererCfg` and `OVRTXRendererCfg` — both because `CameraCfg.renderer_cfg` carries a
  default of its own, the Kit RTX backend, which this stack must never select by accident.
- `deps.frames` is the seam's other side: the fixed rotation between a USD camera prim (OpenGL) and the camera buffers
  (world convention), built from upstream's own euler matrix and resolved lazily.
- `deps.visual`: `ColouredCuboidCfg`, `spawn_coloured_cuboid` and `author_display_color` — a cuboid that authors
  `primvars:displayColor`, the one colour source the ray tracer reads for a procedural body with no bound material
  (`docs/04-hardware` §4). Both its base cfg and the stock spawner it calls are imports only `deps/**` may make.
- `deps.ovrtx_renderer` is the seam's own **renderer backend**, and it is here rather than in `hardware/` for the same
  reason as the two above: it needs the renderer's implementation, not a config class. It holds
  `MultiViewOVRTXRenderer` — **one RTX context for every camera of a config**, loaded once with one `isaaclab_ov` render
  product per camera inside it — and `install_ovrtx_backend()`, which points upstream's renderer factory at it through
  upstream's own `Renderer.register`. `hardware.sensors.renderers` names the installer on the `ovrtx` spec and calls it
  where it builds that backend's config, so the tier above says `renderer: ovrtx` and never states how many render
  products its views cost (`docs/04-hardware` §10).
- **Platform.** Ubuntu 22.04 / 24.04 is the target; this box is Windows 11 (`10.0.26200`), headless, with `pxr` present
  so standalone USD works and no app to boot.
- **The installed stack.** `isaaclab 6.1.18`, `isaaclab_newton 0.13.7`, `isaaclab_tasks 1.10.9`,
  `isaaclab_experimental 0.0.7`, `isaaclab_assets 0.3.5`, `isaaclab_ov 0.4.2`, `ovrtx 0.3.0`,
  `isaaclab_physx 1.1.4` (unused physics), `newton 1.6.0`, `warp-lang 1.17.0`, `mujoco-warp 3.12.0`,
  `torch 2.14.0+cu132`, `usd-core 25.11`, `PyYAML 6.0.3`,
  Python 3.12.14. Every `isaaclab*` comes from the installer's core set; `isaaclab_physx` is the one nothing imports,
  and `isaaclab_ov` is reached exactly where a run names the `ovrtx` renderer (`deps` resolves its config symbol, and
  the feature probe loads it to decide whether `renderer.ovrtx` exists). PyYAML
  is the one non-stack third-party import outside `deps/`: `tasks/config_file.py` only, for the task config files
  (`docs/02-tasks` §6). `isaacsim` is **not** installed: it arrives only under the installer's explicit `isaacsim`
  token.
- **The optional tiers' libraries are imports inside the function that needs them**: `h5py`/`pyarrow` in
  `export/writers/hdf5.py` and `export/writers/lerobot.py` (each inside its `write()`), `torchvision`/`timm` in
  `policy/encoders_blocks.py` (`ResNetEncoder.__init__`, `TimmEncoder.__init__`), `rerun-sdk` in `recording/sdk.py` (named when
  missing), `Pillow` to encode a colour frame and `imageio` for a video at both ends (`docs/11-recording`,
  `docs/10-export` §5). Measured: `import policy` loads neither `torchvision` nor `timm`;
  `torchvision 0.29.0+cu132`, `timm 1.0.29`, `rerun-sdk 0.37.2`; a two-camera ACT at
  `hidden_dim` 64 is 22.59 M parameters against the state-only model's 0.175 M. `timm` is the one *addition* to the
  stack, needed exactly when a model file's `sensors.encoders` names a `timm` block
  (`docs/09-policy` §7a), its weights cached under `~/.cache/huggingface`. **`zarr` is the declared one**, because the
  format is under development: v3 replaced v2's `.zgroup`/`.zarray`/`.zattrs` documents with one `zarr.json` per node
  (`docs/10-export` §5); the store's layout is the library's and what this repository states is what the format
  leaves open - one chunk per array, no compression, metadata as attributes. The **3.1 line** is a *different* fact:
  `isaaclab` requires `typing_extensions==4.12.2` exactly, and zarr 3.2.0's floor on that package passes it (§9).
- All `isaaclab*` are uv editable installs over `thrid-party/IsaacLab/source/*`, so dist version is not repo version:
  `6.1.18` against checkout `VERSION` `3.0.0`. **uv is the only installer, and it is what built this** - including the
  repairs: `deps/installer.py` plans `uv pip install --python <interpreter>`, and on a machine with no uv its first step
  is `python -m pip install uv` (§9). That is also what makes a vendored checkout's *version* legible: the same cuRobo
  clone reports `0.8.0.post1.dev43` under uv's isolated build and `0.0.0` from one that ran without the plugin
  `setuptools_scm` names. Dev GPU: RTX 5070, sm_120, **11.94 GiB**, 48 SMs, CUDA 13.2.

## 3. The runtime slice, determinism and device

- `runtime/cfg.py:InstanceCfg` holds the process-level slice (`device`, `seed`, `num_envs`, `cuda_graph`,
  `physics_preset`, viewer) and `apply(cfg)` is its single writer. `cuda:0` is logical index 0 within
  `CUDA_VISIBLE_DEVICES`, and no `local_rank` mapping exists.
- `InstanceCfg.seed` (default `7`) reaches `cfg.seed` through `apply()`; a wave shares one seed, and a slot's own `seed`
  splits the plan into another wave (`runtime.plan`). **That field is where a tool's `--seed` has to land**, because the
  scene build seeds every generator from `cfg.seed` and overwrites anything seeded before it: `tools/diag_grip_force.py`
  seeded `torch` ahead of the build and its `--seed` therefore changed nothing, while `tools/diag_grasp.py` re-seeds
  before each reset, after the build, which does land.
- Upstream seeds everything: `ManagerBasedEnvWarp` calls `seed(cfg.seed)` through `isaaclab.utils.seed.configure_seed`,
  which seeds `random`, `numpy`, `torch`, `torch.cuda`, sets `PYTHONHASHSEED` and calls **`wp.rand_init(seed)`**;
  `torch_deterministic` is never passed, so `cudnn.benchmark=True` and `cudnn.deterministic=False` stay, with no
  `CUBLAS_WORKSPACE_CONFIG` and no `torch.use_deterministic_algorithms`.
- **Environment variables.** The framework reads exactly one, `OSL_ASSETS` (cache root, `assets/cache.py:cache_root`,
  overridden by `--root`, backstopped by `<repository root>/assets`), and sets none. `configure_seed` sets
  `PYTHONHASHSEED` always and `CUBLAS_WORKSPACE_CONFIG` only when deterministic; `WARP_CACHE_PATH` and
  `OMNI_KIT_ACCEPT_EULA` are unused. `deps.checks.EnvPolicy` is that statement as data; an `OSL_*` variable it does not
  declare is reported under `OSL-VER-002`.
