# Module 03 — Assets

Owns the asset manifest, the cache, three verification states, atomic fetching, the resolver, the CLI, the derived model
cache and the closure check — the **paths**, one per named asset.
`assets/**` is pure stdlib; `tests/assets` covers the cache contract, and declared cache payloads carry frozen sizes and digests.
Depends on `docs/01-dependencies` and `docs/02-tasks`. Stack fact: Newton only, warp-first environments, Ubuntu
production.

## 1. An asset is a declared set of files, not a path

* `assets/manifest.py`: `AssetSpec(name, provenance, origin, files, root_layers, note)` over
  `AssetFile(relative_path, size, sha256, source_url=None)`; unfrozen means `size = 0`/`sha256 = None`, so size is the only check.
* Native model and texture-only sets have no USD root layers; their XML/archive files are inputs to conversion or material authoring.
* Thin root layer: `panda_instanceable.usd` is 8,038 B and references 13 files; alone it spawns an empty prim.

| Set | Provenance | Files | Declared | Root layer(s) |
|---|---|---|---|---|
| `franka_panda` | `nucleus` | 14 | 10,144,019 B (10.1 MB) | `panda_instanceable.usd` (8,038 B) |
| `cups` | `https` | 3 | 1,169,342 B (1.2 MB) | `objects/task_assets/move_cup/cup_<colour>.usd` |
| `vase` | `https` | 2 | 7,244,189 B (7.2 MB) | `objects/task_assets/vase_wiping/vase.usda` |

* **`assets/pads/` is a committed asset and not a cache entry.** A gel pad is a tetrahedral mesh a *mesher* produced
  (`meshpy`, which this stack does not carry as a dependency), so it is not reproducible here and cannot be a derived
  cache keyed by content the way §6's model files are. Two pads are tracked: Taccel's own fabricated one, **15,872 bytes**
  of JSON written by `tools/pad_asset.py` from a Taccel checkout's `.vtk`+`.pkl`, and the **lattice** a tactile sheet
  actually runs, **13 lines** of JSON that state a cell size and a count and build the body (`tools/pad_lattice.py`).
  Both are the one asset class small enough to track rather than fetch. `docs/04-hardware` §14.1 states both formats;
  `assets/wrappers/*.usda` is the precedent for a committed file under `assets/` that no manifest declares.

* **The vase is the one *painted* set.** Its mesh carries `primvars:st` and its material binds a 2048 x 2048 JPEG albedo,
  so it is the only declared object whose surface is a texture rather than a flat colour; the kit can put it on the table
  (`tasks.kit.vase_object_cfg`, and `docs/04-hardware` §9 for what the tracer does with it). It is also the only set
  whose closure is *clean*: 1 layer + 1 asset, both inside the cache, 0 render-only warnings.

* `Provenance.NUCLEUS` and `Provenance.HTTPS` download; `Provenance.LOCAL` copies from an explicit source directory.
  `url_for()`/`source_for()` build every origin path.
* Cups and vase come from [OpenTacBench](https://github.com/Apiecehann/OpenTacBench) commit
  `95e3d73f22d20d6d382b35f53b49650c6ae059b7`, via its raw HTTPS asset URLs. Their existing sizes and SHA-256
  digests are retained; no local upstream checkout is required. The manifest records the fixed source revision,
  while downloaded geometry and textures remain an untracked cache.
* Layout is `<root>/<spec.name>/<relative_path>`; `cache_root()` prefers the argument, then `$OSL_ASSETS`, then
  `REPO_ROOT / "assets"`, and creates nothing.
* `NUCLEUS_ASSET_ROOT` = `https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.0`,
  mirroring `persistent.isaac.asset_root.cloud` in upstream's `apps/isaaclab.python.kit`, read as a *config file* and
  not booted; a test asserts the two agree.

## 2. Verification and fetching

* `verify_asset(spec, root, check_digest=False) -> (CacheStatus, tuple[FileStatus, ...])`, per file in manifest order.
* `MISSING` = no file present; `COMPLETE` = every file satisfies the manifest; `PARTIAL` = everything else.
* `FileStatus.ok = present and size_ok and digest_ok is not False`; the digest is checked only when frozen and asked.
* A truncated file is worse than missing: it passes an existence check and fails later as an unreadable prim, mid-scene.
* `require_complete()` is digest-free: hashing ~11 MB per environment construction buys nothing after `fetch_asset`.
* `assets/fetch.py`: `fetch_file`, `fetch_asset`, `fetch_all`, `freeze_asset`, `freeze_source_lines`, `AssetFetchError`.
* Files go to a sibling `<name>.part` then `os.replace`, and nothing in the framework calls the fetcher: a run must
  never stall on a download.
* `_download(..., attempts=4)` resumes with `Range: bytes=<written>-`, restarts when the server answers no `206`, and
  retries `URLError`/`HTTPError`/`TimeoutError`/`OSError` at a 60 s timeout in 1 MiB chunks; failure raises
  `AssetFetchError("could not download <url> in 4 attempts: <last error>")`.
* `Provenance.LOCAL` copies with `shutil.copyfile` then checks the size; a missing source raises `AssetFetchError`.
* Measured: the bucket ended a response at 69,206 of 117,851 declared bytes (`Props/instanceable_collision_meshes.usd`).

## 3. Resolver and CLI: named assets become local paths, one command mutates the cache

* `assets/registry.py`: `franka_usd_path`, `cup_usd_path`, `cup_rigid_usd_path`, `vase_usd_path`, `vase_rigid_usd_path`,
  `require`, `require_complete`, `available`, `AssetCacheError`.
* Each lookup verifies the whole set and returns an absolute cache path; no `https://` URL reaches the simulator.
* Unknown names raise `KeyError`; an incomplete cache raises `AssetCacheError`.
* `require_complete` raises `AssetCacheError("asset set '<name>' is <status> in <cache>/<name> (<what> needs it):`
  `<up to 4 failing paths>, +N more\n  fix: python -m assets fetch <name>")`.
* `available()` returns name to `CacheStatus`; `tools/run_task.py` writes it to `assets.json` before the scene is built.
* `python -m assets list|fetch|verify|freeze|convert [names|files] [--root] [--force] [--digest] [-q] [-v]`; `--root` is
  global, `--force` is `fetch`/`convert`, `-q` is `fetch`-only, `--digest` is `list`/`verify`-only, `-v` is `list`-only.
* Exit codes: 0 success, 1 verification failure, 2 fetch/freeze/conversion failure; a usage error exits 2 from
  `argparse`, never 3.
* `fetch` exits 2 unless all sets are `complete`; `freeze` refuses an incomplete cache and prints `AssetFile` lines.
* `convert` prints one `[converted]`/`[cached]` line per file and exits 2 if any file was refused (§6).

## 4. Closure check and USD wrappers

* `tools/asset_closure.py` answers "does this set compose offline?" without an app or the network; missing `pxr` exits 3.
* It opens each root layer with `Usd.Stage.Open`, prints default prim, up axis and meters-per-unit, then walks
  `UsdUtils.ComputeAllDependencies`, classifying each entry `local`/`remote`/`outside`/`UNRESOLVED`.
* Non-local or unresolved USD layers are problems (exit 1); non-USD assets are render-only warnings, `--strict` fails.
* Measured: franka is 14 layers + 0 assets, all 14 inside the cache (`default prim=panda`, `up=Z`, `mpu=1.0`); each cup
  is 1 layer inside the cache; the vase is 1 layer + 1 asset inside the cache with 0 warnings; the render-only warnings
  are exactly 4, one `OmniPBR.mdl` per cup.
* `Props/instanceable_collision_meshes.usd` carries 11 `physics:approximation = convexHull` attributes.
* `assets/wrappers/*.usda`: four committed layers of 22 to 40 lines, reached via `cup_rigid_usd_path(color)` and
  `vase_rigid_usd_path()`.
* Cause: the cached cup layer has no `PhysicsRigidBodyAPI`, and upstream's `spawn_from_usd` calls
  `schemas.modify_rigid_body_properties`, which returns `False` without applying the schema, while shape spawners call
  `define_rigid_body_properties`, which applies it; the raw layer fails with `Expected exactly one RigidBodyAPI prim`.
* **The vase's wrapper also adds a collider**, which the cups' do not need: the cup layers declare `PhysicsCollisionAPI`
  and the vase layer declares none, so without an override on the referenced mesh the body has no collider, the
  mass-properties API measures nothing, and it is a zero-mass body that falls through the table. The override is on the
  wrapper's own prim (`over "body"`), so the geometry is still the cache's bytes.
* A wrapper references the cached file, so geometry stays upstream bytes and the digests keep proving the origin.
* Trap: raw default prim `cup_<colour>` vs wrapper's `cup`, so `/cup` resolves only via the wrapper; USD cups need
  `cup_spawn_mode="usd"`.

## 5. Known limits

* `scipy` (1.18.1, present only in the `newton` conda environment) is required by Newton for convex-hull collision
  meshes; without it `remesh_convex_hull` raises and `newton/_src/sim/builder.py:6578` only warns
  `Falling back to bounding_box.`, so every collision mesh degrades and the 11 `convexHull` declarations are pointless.
* Measured cup: 43.70 cm³ of material in a 239.22 cm³ envelope (18.3 % solid), 92.5 mm tall, r = 23.25 mm at the base.
* At `CUP_DENSITY = 1000`: 0.0437 kg = 0.429 N vs the 2.50 N proxy, so `control/scripted.py` forces are 5.8x out.
* The default cache root is inside the package; downloaded USDs and textures sit next to `manifest.py`, untracked.
* The four `OmniPBR.mdl` warnings (§4) are not resolvable without an app: MDL material resolution needs one. A
  **texture** resolves (§6).

## 6. Model files: a URDF or an MJCF becomes a spawnable asset

* A model file is a *source* format and this stack simulates USD, so loading one converts it:
  `urdf-usd-converter` and `mujoco-usd-converter` (declared pins, docs/01-dependencies §9).
* IsaacLab's own `UrdfFileCfg`/`MjcfFileCfg` are **not** that route here: they enable the
  `isaacsim.asset.importer.urdf`/`.mjcf` extensions through `omni.kit.app`, so they need an app to boot. The libraries
  are that pipeline's Kit-free half. `deps/models.py` calls them in the isolated converter environment
  (docs/01-dependencies §16); a model file loads without an app or mixed OpenUSD binaries.
* `deps/models.py` owns the format rule and the call; `assets/models.py` owns the cache. The seam is imported by
  `assets`, never the other way, and the converters are not imported by `assets/**` at all.
* **One suffix rule.** `.urdf` is a URDF; `.xml` and `.mjcf` are MJCF; anything else is refused with the list. A URDF is
  XML too, so the extension is the only thing that tells the two apart.
* **The cache is derived, so its key is content**: `<root>/models/<stem>-<12 hex of sha256>/`, with a `source.json`
  recording the source path, format, size, full digest and the root layer's name inside the entry.
  `converted_usd_path()` converts on miss, `force=True` (CLI `--force`) converts again.
* Conversion goes through `<entry>.part` and `os.replace` — the same rule a truncated download follows.
* **What comes out**: a root layer `<stem>.usda` referencing `Payload/{Contents,Geometry,Materials,Physics}.usda`, an
  articulation root on the root link, one rigid body per link, joints named after the source, and a texture the source
  named copied into `Payload/Textures/` next to `primvars:st` UVs. It spawns through `UsdFileCfg` like any cached USD.
* **Measured.** A two-link URDF (primitive geometry, no mesh files) converts in **0.3 s** to a layer whose articulation
  root, 2 rigid bodies and `hinge` joint survive into Newton as **2 bodies / 4 shapes / 2 joints**. A textured MJCF quad
  converts to a mesh whose Newton `Mesh` carries `texture=<payload>/Textures/checker.png` and `uvs`, which is what the
  Warp tracer samples (`NewtonWarpRendererCfg.enable_textures` defaults to `True`, docs/04-hardware §4).
* **Textures work.** Newton's `Mesh` carries `texture` + `uvs`, all three importers populate them (USD
  `UsdUVTexture`+`primvars:st`, URDF `<texture filename>`, MJCF `<texture file>`), and the tracer samples them. The
  **cups are not painted** — they carry a display colour and upstream's `OmniPBR.mdl` is not resolvable — while the
  **vase is**, and a converted model file is: that is the two routes a texture reaches this stack by, an asset that
  already binds a map and a model file converted from one that names it.
* **Capabilities.** `model.urdf`/`model.mjcf` are published when their converter resolves (docs/01-dependencies §4), so a task can
  name one in `requires` instead of failing inside a scene build.
* Traps: the converter writes a **directory**, not a file, so a cache entry is a directory; a mesh or texture the model
  *references* is not hashed, so editing one in place needs `--force`; and editing the model file itself moves the entry
  rather than overwriting it, which is deliberate.

## 7. Workbench reference assets

The optional `embodied_*` sets are declared in `assets/sources/embodiedswe.json`.
Each file has its own immutable source URL, byte count and SHA-256, allowing
GitHub text layers and Hugging Face binary assets to share the same relative tree.
`AssetFile.source_url` overrides the set origin only for that file.
The existing fetcher verifies and atomically installs these files.

Source code is pinned to EmbodiedSWE `433d0ceedc2c5acf58551f4b3502b2cd1c7e8f1b`;
the asset dataset is pinned to `62fab5b70ccb0103c60c4ca39236abae2cc8e900`.
Use `uv run python -m assets fetch embodied_bulb` to fetch an individual set.
The migration and its validation scope are Module 02 §14.

The optional `menagerie_robotiq` set contains the Robotiq 2F-85 MJCF and
meshes from Google DeepMind MuJoCo Menagerie at
`4d038b3feae26ec82b46a4d586379114012a8ac7`. Its BSD-2-Clause license and
upstream model notes are included. Conversion is a derived cache operation;
the downloaded MJCF and mesh files remain immutable.

The optional `workbench_materials` set pins ambientCG Wood050 and Wood051 1K PBR
archives by SHA-256. They are [CC0](https://docs.ambientcg.com/license/);
the source pages are [Wood050](https://ambientcg.com/view?id=Wood050) and
[Wood051](https://ambientcg.com/view?id=Wood051). Only the colour and
OpenGL normal maps are extracted into the derived scenery cache.

## 8. Phase-one tabletop collection

The optional `tabletop_<name>` sets in `assets/sources/tabletop.json` contain
six Poly Haven USD models and eight ambientCG 2K PBR archives, with CC0 source
pages, file sizes and SHA-256 digests. Fetching uses the same cache and CLI as §2.
Source layers remain immutable; derived placement and collision wrappers belong
in the model cache. Model dimensions are read in metres from their USD metadata;
the wrapper normalizes up-axis and places the lowest vertex on the work surface.
Appearance maps, collision parameters and acoustic parameters are separate inputs.
The Warp preview reads diffuse maps; full normal/roughness/metallic shading is
a renderer capability, never inferred from a successful archive download.

## 9. Local audio-task surface maps

`tools/import_audio_materials.py` imports the user's unpacked ambientCG
`MATERIAL/4K-PNG` directory into `assets/models/audio-materials` by default.
It selects Metal027 and Wood001, makes bounded-resolution PNG maps, and records
source/output checksums in that derived cache. It never alters the source files
or fetches replacements. The source root is a CLI option, not a machine path
embedded in a task. Run `--help` for all options; the invocation lives in
`examples/import_audio_materials/`. Map provenance is retained by material ID.
These maps describe appearance only; Module 02 §§18, 19, 20, 21 state the physical models.
