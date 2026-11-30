# 07 Visualization — what there is to watch, the viewer backends and debug draw

## 1. What there is to watch

- Three stages, and only two of them have anything to draw: **collect** and **eval** run a simulator, so a person can
  watch one live (§3, §4) and afterwards watch what it saw (§8). **Train** runs no simulator — `tools/train_task.py` is
  a torch loop over a dataset — so its progress is its own per-epoch line and its result is a checkpoint
  (`docs/09-policy`). A viewer cannot be attached to it.
- Owns `visualization/`: `viewer.py` (the backends), `video.py` (a recording turned into mp4s), `software.py` (the
  state-drawn panel) and `reproject.py` (a recorded frame seen through another lens).
- Rule: **if a change alters what physics does, what an observation holds or what a dataset stores, it is not a
  visualization change.** The only question this module answers is what a person looks at.

## 2. What a viewer draws

- **The renderer is a camera's, not a viewer's.** `RENDERER_TYPE` is `newton_warp` — a `deps.facts` constant, stated
  with the vision ladder in `docs/01-dependencies` §2 — and the sensor a mount builds renders through it unless its own
  entry names another backend (`docs/04-hardware` §10, `docs/02-tasks` §13). A viewer draws the *scene* through its own
  backend and never consumes a camera frame: the two pipelines share the physics state and nothing else, which is why a
  run can be watched with no camera and recorded with no viewer.
- The **ladder** is two rungs plus a camera: **V0** — nothing is drawn, no viewer and no camera; **V1** — a viewer is
  attached and draws the scene (§3, §4); and the camera tier, which is a *sensor* and lives in `docs/04-hardware` §4,
  not a rung of a viewer ladder.

## 3. The three visualizer backends

`_VISUALIZER_TYPES = ("newton", "rerun", "viser")`; `supported_visualizer_types()` returns the sorted tuple. Each is
served by this process — one native window, two over HTTP — so watching a run needs no app, no viewport and no Kit.
Upstream ships a fourth, `kit`, which needs an Isaac Sim app; it is not a backend here.

- `newton` → `NewtonVisualizerCfg`, `requires_newton_model=True`: `show_collision`, `show_contacts`, `show_com`,
  `show_joints`, `show_inertia_boxes`, `show_springs`, `enable_sky`, `enable_wireframe`, `update_frequency`.
- `rerun` → `RerunVisualizerCfg`, `requires_newton_model=True`: `record_to_rrd`, `app_id`, `bind_address`,
  `grpc_port=9876`, `web_port=9090`, `open_browser`, `keep_historical_data`, `keep_scalar_history`.
- `viser` → `ViserVisualizerCfg`, `requires_newton_model=True`: `record_to_viser`, `port`, `share`, `label`, `verbose`.
- Shared `VisualizerCfg`: `eye=(4.0,-4.0,3.0)` [m], `lookat=(0,0,0)`, `focal_length=12.0`, `max_visible_envs=None`.
- `open_browser` exists on `rerun` and `viser` only; setting it on the native `newton` viewer is a `TypeError`.
- A missing package through `sim.visualizer_cfgs` is **logged and skipped**; through `--viz <type>` it **raises
  `RuntimeError`** naming the type, so a healthy-looking run is not evidence that a visualizer ran.
- `visualization/viewer.py`: `VIEWER_TYPES`, `FRAMING` = `eye=(1.5,-1.1,0.85)`, `lookat=(0.5,0.0,0.05)` [m, world] —
  the shared default looks at the robot's base from 4 m away, so the grasp happens in a corner of the frame.
- `viewer_cfg` defaults to `visible_envs=1` (env 0 only, and the **first** environment rather than a random one: a view
  that jumps between worlds cannot be used to watch a demonstration); `viewer_url` gives `:8080` (`viser`),
  `:9090` (`rerun`).
- `viewer_cfg` refuses a name outside `VIEWER_TYPES`, and the argument parser's `--view`/`--viz` `choices` come from the
  same tuple, so a name that is not a backend cannot be typed either.
- Trap: a GBK console plus the rerun box-drawing banner raised `UnicodeEncodeError` inside `sim.render()` → `env.step`;
  `ensure_utf8_streams()` sets stdout/stderr to UTF-8 with `errors="replace"`, and `viewer_cfg` calls it.

## 4. What makes a viewer draw: `is_rendering`

- `is_rendering` = `_has_gui or _has_offscreen_render or get_setting("/isaaclab/render/rtx_sensors") or
  bool(resolve_visualizer_types()) or _xr_enabled`.
- The warp RL env reads it once per step (a pre-boot choice); `update_visualizers()` no-ops with no visualizer.
- Consequence: with no viewer, GUI or offscreen render, an env steps without rendering anything at all (V0). Measured
  here (2-env Play cfg): `is_rendering` is `False` at construction and after 5 steps, the visualizer cfgs and the
  resolved set are `[]`, and `render_interval`/`decimation` are `4`/`4`.
- **A camera is not gated by any of it** — it sets no `rtx_sensors` flag and needs no `sim.render()`, because the read
  is what produces the frame (`docs/04-hardware` §4). So `is_rendering False` is a statement about viewers.
- Cost, measured with `--view viser` at 1 env: **7.98 steps/s** against a headless run's hundreds. What a viewer
  leaves behind is small: under `--view rerun` at 240 steps the run directory's `view.rrd` is **28,709 bytes**.
- `viewer_cfg`'s `visible_envs` and the CLI's `--max_visible_envs` are a viewing cost, not a simulation one: every world
  is simulated either way, and a backend told to draw 1024 of them is unusable as well as slow.

## 6. Debug draw: `VisMarkerRegistry`

- `SimulationContext` owns `vis_marker_registry = VisMarkerRegistry()`.
- API: `add_callback`, `add_debug_vis_callback`, `clear_debug_vis_callback`, `remove_callback`, `set_group`.
- Registration happens when `debug_vis=True`; dispatch needs a visualizer reporting `supports_markers()`.
- Marker geometry is `isaaclab.markers.VisualizationMarkers` / `VisualizationMarkersCfg`.
- Trap: `debug_vis=True` with no marker-capable visualizer draws nothing and raises nothing.
