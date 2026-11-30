"""The two backends on the task's own scene: what each draws, and the depth plane the RTX one cannot fill.

`tests/hardware/test_renderers.py` holds the tier's *rules* without a GPU. This file holds the measurements those rules
are stated about: a frame from each backend on the task's own scene, taken the way a run takes them — by naming the
backend. The upstream fact the refusal rests on (the backend advertises ``DEPTH`` and authors one render var, so the
pair comes back with a plane of zeros) is pinned without a scene in `tests/deps/test_ovrtx_backend.py`, where reading
the stack is allowed.

**A build is what this file costs**, ~20 s of Newton scene, and this stack keeps one live simulation per process — so a
sensor block is built once and every case that has something to say about what it drew reads that render: the tracer's
scene frame and the RTX one are each drawn for their own case and then compared in a third, and the re-lensed scene is
one build read by the two cases about it. The *frames* are kept and the *scene* is not: each build still steps, reads
and closes before the next one opens (:func:`_rendered`). What a case asks for is one of:

* the tracer's, which is the pair this repository's numbers were taken with — shaded, **with** live depth;
* the RTX backend's, named the way a run names it — shaded, with **no** depth plane at all, and not the tracer's picture;
* the RTX backend's **wrist** view, which is the mount inside the palm and the frame the mount's own near plane
  exists for (the ``clipping_range`` the shipped ``wrist`` entry states, ``examples/configs/move-cup.yml``);
* and the RTX backend's **two views at once**, which is what ``deps/ovrtx_renderer.py`` exists for: one stage with one
  render product per camera, behind the single backend upstream's render context hands out, so the pair is two pictures
  rather than one picture twice.

**The tracer's frame is measured wherever a scene can be built; the RTX ones ask for their wheel themselves.** ``ovrtx``
is a rendering path a machine chooses (``docs/01-dependencies`` §11), so the four tests that name that backend skip on a
machine that never installed it, and the tracer's own two still measure the reference frame there.
"""

from __future__ import annotations

import functools
from dataclasses import replace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
wp = pytest.importorskip("warp")
pytest.importorskip("isaaclab")

from assets.cache import CacheStatus, verify_asset  # noqa: E402
from assets.manifest import get_spec  # noqa: E402
from hardware.sensors.camera import (  # noqa: E402
    CAMERA_KIND,
    frames_from_sensor,
    prim_frame,
    to_nhwc,
)
from hardware.sensors.lens import (  # noqa: E402
    MODE_FISHEYE_EQUIDISTANT,
    LensModel,
    covering_pinhole,
    pixel_map,
)
from hardware.sensors.renderers import (  # noqa: E402
    RENDERER_NEWTON_WARP,
    RENDERER_OVRTX,
)
from runtime.cfg import InstanceCfg  # noqa: E402
from tasks.cfg import SensorsCfg  # noqa: E402
from tasks.config_file import load_task_config  # noqa: E402
from tasks.move_cup.cfg import MoveCupPlayCfg  # noqa: E402
from tasks.move_cup.env import MoveCupEnv  # noqa: E402
from visualization.reproject import reproject  # noqa: E402
from tests.integration._renderer_frames import warm_frames  # noqa: E402

pytestmark = pytest.mark.slow

VIEW = "scene"
"""The view every frame here is taken through, unless a test names another.

The *scene* view, because it is the one that looks at the whole workspace through a 58-degree pinhole: a flat frame and
a shaded one are many colours apart there. The **wrist** view is the other one a test here builds, and it is the
backend's own hard case: the mount sits inside the palm's shell, which a prim-reading backend draws unless the near
plane starts past it — the range the mount states, measured end to end below (``docs/04-hardware`` §10).
"""

SHEET = "examples/configs/move-cup.yml"
"""The shipped task sheet, which is the one place a camera is defined (`docs/02-tasks` §13)."""


def _sensors(
    views: tuple[str, ...],
    *,
    renderer: str = RENDERER_NEWTON_WARP,
    backends: dict[str, str] | None = None,
    **lens: object,
) -> SensorsCfg:
    """Returns the sensor block this file builds: the sheet's entries, at this run's backend and lens.

    The mount is **data** in the sheet — the same numbers ``docs/04-hardware`` §13.1 records — so this file states no
    camera of its own. A lens stated here is restated **on every named entry**, which is what a per-camera statement is:
    both shipped entries state a perspective pinhole of their own, and an entry's own field overrides a run-wide one.
    ``backends`` is the other per-entry statement and the same shape: a view named in it carries that backend on its own
    entry, and every other view keeps the run-wide ``renderer``. Neither camera is **observed** — the sheet states no
    role on either, and this file measures what a backend *draws*, not what the MDP is handed. Every non-camera entry is
    kept, because the contact sensors are the MDP's own gripper signal and a run that dropped them would not step at all.
    """
    sheet = load_task_config(SHEET).sensors
    others = tuple(entry for entry in sheet.entries if entry.kind != CAMERA_KIND.name)
    chosen = backends or {}
    cameras = tuple(replace(sheet.entry(view), renderer=chosen.get(view, ""), **lens) for view in views)
    return SensorsCfg(entries=(*others, *cameras), renderer=renderer)


FISHEYE_FOV_DEG = 120.0
"""The field of view the re-lensing test asks for [deg] — a real fisheye, and inside the covering pinhole's cap.

Chosen as the widest thing worth calling a fisheye that the route can still deliver at this tier's 16:9 grid: its frame
reaches **68.84** deg at the corners where the cap is 75, its covering pinhole is **106.58** px where the mount's own
lens is 229.18, and the centre is therefore magnified **4.62** times in area
(:func:`hardware.sensors.lens.cover_magnification`). The cap's own boundary — 130.7 degrees across, refused at 135 — is
pinned without a render in ``tests/hardware/test_lens.py``.
"""

MIN_DISTINCT_COLOURS = 8
"""How many colours a frame of this scene must hold to be a picture of it rather than a fill ``-``.

The constant frame this project once recorded as a broken renderer had **one**. Measured: the tracer's frame holds
**742** distinct colours and the RTX frame **2045**, so the bound separates "shaded" from "flat" by two orders of
magnitude rather than by a chosen margin (`tools/diag_camera.py` measures the same quantity).
"""

SPREAD_PX = 400
"""How many pixels of the lens pair may differ by more than 8 of 255 before the delivered frame is not this lens ``-``.

**A bound on a *count*, derived from the covering pinhole's own** — which is the map the delivered frame must not be:
that pinhole moves **7,772-7,776** of the frame's **129,600** pixels over runs of the test below, so a bound a twentieth
of that separates "this lens's map, gathered two ways" from "the pinhole it was drawn through". Measured the same way,
the pair differs by more than 8 of 255 on **0** pixels and its worst pixel is **1** of 255, because both sides of it are
the same render rather than two builds of one scene (``_lens_render``); the covering pinhole's own worst pixel reads
**135-137**, one rasterised edge against the lens's single ``uint8`` step. **The *maximum* is a different quantity and is
not what this number is set by**: the *area* is what separates the routes, and one route's area is a twentieth of the
other's (`tests/integration/test_renderer_backends.py`).
"""


def _require_cuda_and_assets() -> None:
    """Skips unless a CUDA device and the robot asset set are available, the way the camera render test does."""
    if not wp.get_cuda_devices():
        pytest.skip("needs a CUDA device")
    status, _ = verify_asset(get_spec("franka_panda"))
    if status is not CacheStatus.COMPLETE:
        pytest.skip(f"asset set franka_panda is {status.value}; run: python -m assets fetch franka_panda")


def _render(sensors: SensorsCfg) -> dict[str, tuple[np.ndarray, np.ndarray | None]]:
    """Builds the play scene with the block's cameras, steps it once, and returns one ``(rgb, depth)`` per view.

    One scene per call and closed on the way out, which is load-bearing rather than tidy: this stack keeps one live
    simulation per process, so a scene left open makes the next build fail on a prim that already exists. The camera
    configs are built by the environment as well as by the config, so nothing here may be adjusted on the scene after
    the fact — what a backend is asked for is decided by the sensor block and nothing else.

    Args:
        sensors: The sensor block to build: the sheet's cameras at this run's backend and lens, in panel order.

    Returns:
        View name to ``(rgb, depth)``: the frame as ``(h, w, 3)`` ``uint8`` and the depth plane as ``(h, w)``
        ``float32`` [m], or ``None`` when that camera was never asked for depth.
    """
    _require_cuda_and_assets()
    cfg = MoveCupPlayCfg(sensors=sensors)
    InstanceCfg(num_envs=1).apply(cfg)
    env = MoveCupEnv(cfg)
    try:
        action = torch.zeros((env.num_envs, env.action_manager.total_action_dim), device=env.device)
        action[:, -1] = 1.0
        env.step(action)
        if RENDERER_OVRTX in (sensors.renderer, *(e.renderer for e in sensors.entries)):
            warm_frames(env, sensors.views)
        return {view: frames_from_sensor(env.scene[f"camera_{view}"]) for view in sensors.views}
    finally:
        env.close()


_RENDERS: dict[str, dict[str, tuple[np.ndarray, np.ndarray | None]]] = {}
"""The frames this module has already drawn, one render per sensor block, by that block's own statement [-].

A build is what this file costs, and three of the cases below ask for a block another case asked for first: the tracer's
scene frame and the RTX one are each drawn for their own case and then compared in a third. So the *frames* are kept and
the *scene* is not — :func:`_render` still builds, steps, reads and closes one scene per distinct block, which is what
one live simulation per process requires. The key is the block's own statement, field by field, so a case that asks for
another backend, lens or view set gets a render of its own rather than one drawn for something else; and no case depends
on which of them asked first, because every entry is a pure function of the key it is filed under.
"""


def _rendered(sensors: SensorsCfg) -> dict[str, tuple[np.ndarray, np.ndarray | None]]:
    """Returns this sensor block's frames, drawing them the first time some case asks for them.

    Args:
        sensors: The sensor block to build, or one an earlier case in this file already built.

    Returns:
        View name to ``(rgb, depth)``, as :func:`_render` returns them: the frames are read by every case that asks for
        them and written by none of them.
    """
    key = repr(sensors)
    if key not in _RENDERS:
        _RENDERS[key] = _render(sensors)
    return _RENDERS[key]


def _frame(sensors: SensorsCfg) -> tuple[np.ndarray, np.ndarray | None]:
    """One view's frame and depth plane, from a scene that carries that view alone.

    Args:
        sensors: The sensor block to build; it names exactly one view.

    Returns:
        ``(rgb, depth)`` as :func:`_render` returns one view's.
    """
    rgb, depth = _rendered(sensors)[sensors.views[0]]
    return rgb[0], depth


@functools.lru_cache(maxsize=1)
def _lens_render() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """One re-lensed scene, built once: the frame the mount's lens is handed, the frame the prim drew, and that read again.

    **One build rather than two, and that is the measurement rather than a saving.** The claim below is about the *map* a
    re-lens applies, so both sides of it have to be one render's pixels: the delivered frame is this tier's device gather
    of the frame beneath it, and a source frame taken from a second scene would put that renderer's own run-to-run
    movement inside a comparison that is not about the renderer. The camera is built through the mount's own fisheye, and
    ``camera_cfg`` authors the covering pinhole the prim can carry; ``install_resample`` is what turns one into the other
    on the way out.

    The frames come from one rendered buffer and in this order: ``frames_from_sensor`` renders the due camera and hands
    back the *delivered* frame, ``prim_frame`` reads the renderer's own buffer, which ``_resample_lens`` leaves untouched
    by design — and the third is that first accessor called twice, which is what the case after this one asks about. Both
    cases read this one render for the same reason: a second build of it would put the renderer's own movement into a
    claim about one frame read twice, and the two reads have to be adjacent for that claim to be about reading at all.

    Returns:
        ``(delivered, drawn, again)``, all three ``(270, 480, 3)`` ``uint8``: the frame the mount's lens is handed, the
        frame the prim drew for it, and that delivered frame read a second time.
    """
    _require_cuda_and_assets()
    cfg = MoveCupPlayCfg(
        sensors=_sensors((VIEW,), renderer=RENDERER_OVRTX, projection=MODE_FISHEYE_EQUIDISTANT, fov_deg=FISHEYE_FOV_DEG)
    )
    InstanceCfg(num_envs=1).apply(cfg)
    env = MoveCupEnv(cfg)
    try:
        action = torch.zeros((env.num_envs, env.action_manager.total_action_dim), device=env.device)
        action[:, -1] = 1.0
        env.step(action)
        warm_frames(env, (VIEW,))
        sensor = env.scene[f"camera_{VIEW}"]
        delivered = frames_from_sensor(sensor)[0]
        again = frames_from_sensor(sensor)[0]
        drawn = to_nhwc(prim_frame(sensor).torch)[..., :3][0].to("cpu").numpy().astype(np.uint8)
    finally:
        env.close()
    return delivered[0], drawn, again[0]


def _distinct_colours(frame: np.ndarray) -> int:
    """Returns how many distinct colours a frame holds [-]."""
    return int(np.unique(frame.reshape(-1, 3), axis=0).shape[0])


def test_the_warp_tracer_draws_the_scene_and_fills_a_depth_plane() -> None:
    """The reference frame: the backend every number in this repository was measured with.

    Both halves of the tier's data types are asserted here and not below, because this is the backend they belong to:
    a shaded frame *and* a depth plane with real hits in it.
    """
    rgb, depth = _frame(_sensors((VIEW,)))
    assert rgb.shape == (270, 480, 3) and rgb.dtype == np.uint8
    assert _distinct_colours(rgb) > MIN_DISTINCT_COLOURS, f"the tracer drew {_distinct_colours(rgb)} colours"
    assert depth is not None, "the tracer was asked for depth and returned no plane"
    hit = float((depth > 0.0).mean())
    assert hit > 0.1, f"only {hit:.4f} of the tracer's depth plane hit anything"
    # The scene camera looks past the table into the room's open side, so most of the frame misses and is the sentinel.
    assert hit < 1.0, "every pixel of the tracer's depth plane hit, which no camera looking at this room does"


def test_the_rtx_backend_draws_the_scene_without_a_depth_plane() -> None:
    """Naming the backend the way a run names it: shaded, colour only, and no depth buffer to mistake for data.

    This is the whole point of the tier asking the backend's *spec* for its output kinds — the camera is built for
    ``rgb`` alone, so there is no plane here at all rather than one that is uniformly zero.
    """
    pytest.importorskip("isaaclab_ov")
    rgb, depth = _frame(_sensors((VIEW,), renderer=RENDERER_OVRTX))
    assert rgb.shape == (270, 480, 3) and rgb.dtype == np.uint8
    colours = _distinct_colours(rgb)
    assert colours > MIN_DISTINCT_COLOURS, f"the RTX backend drew {colours} colours"
    assert int(rgb.max()) > 0, "the RTX frame is uniformly black, which is what a mis-pinned ovrtx renders"
    assert depth is None, "the RTX camera was never asked for depth, so it must not publish a plane"


def test_the_two_backends_draw_different_pictures_of_one_scene() -> None:
    """Two backends, one scene: the frames are not the same picture, so "RTX is on" is visible in the pixels.

    The tracer shades from its own light and the model's per-shape colours; the RTX backend shades from the USD's own
    materials and lights. Two renders of one step therefore differ everywhere, and a run that named the second backend
    and got the first's frame would be a name that resolved to nothing.
    """
    pytest.importorskip("isaaclab_ov")
    tracer, _ = _frame(_sensors((VIEW,)))
    rtx, _ = _frame(_sensors((VIEW,), renderer=RENDERER_OVRTX))
    assert tracer.shape == rtx.shape
    differing = float((np.abs(tracer.astype(np.int16) - rtx.astype(np.int16)).max(axis=-1) > 0).mean())
    assert differing > 0.5, f"only {differing:.4f} of the frame differs between the two backends"


def test_the_two_backends_draw_two_views_of_one_scene_at_once() -> None:
    """**The mixed run**: one scene, one process, a tracer camera and an RTX camera drawing at the same time.

    The two backends are not two settings of one renderer — they are handed different things (``docs/04-hardware`` §10)
    — and a run states one *per camera*, so this is the case that feature exists for: the wrist view on the tracer,
    which is handed the mount's rays and fills a depth plane beside its colour, and the scene view on the RTX library,
    which reads the camera prim and publishes colour alone. Both are pictures rather than fills, and the depth plane is
    present for exactly one of them — which is the backend's own published kind following the camera rather than the run
    (``RendererSpec.data_types``, ``docs/04-hardware`` §10.1).

    **The RTX camera comes first in this block**, and that is the harsher order rather than an accident: the appearance
    of the scene is resolved from a camera sensor, and the camera a mixed run must *not* ask for the tracer's model is
    the prim-reading one (``hardware.sensors.appearance.tracer_appearance``, whose ``views`` argument exists for
    exactly this). A run whose entries are in the other order would pass either way.
    """
    pytest.importorskip("isaaclab_ov")
    frames = _rendered(
        _sensors(
            ("scene", "wrist"),
            backends={"wrist": RENDERER_NEWTON_WARP, "scene": RENDERER_OVRTX},
        )
    )
    scene, wrist = frames["scene"], frames["wrist"]
    for view, (rgb, _depth) in frames.items():
        assert rgb.shape == (1, 270, 480, 3) and rgb.dtype == np.uint8, view
        colours = _distinct_colours(rgb[0])
        assert colours > MIN_DISTINCT_COLOURS, f"the {view} view drew {colours} colours"
        assert int(rgb.max()) > 0, f"the {view} view is uniformly black"
    assert scene[1] is None, "the RTX camera was never asked for depth, so it must not publish a plane"
    assert wrist[1] is not None, "the tracer camera's own pair is colour *and* depth"
    hit = float((wrist[1][0] > 0.0).mean())
    assert hit > 0.1, f"only {hit:.4f} of the tracer's depth plane hit anything, so it was not drawn by the tracer"
    differing = float((np.abs(wrist[0][0].astype(np.int16) - scene[0][0].astype(np.int16)).max(axis=-1) > 0).mean())
    assert differing > 0.5, f"only {differing:.4f} of the two views differ"


def test_the_rtx_backend_draws_the_wrist_view_its_mount_asks_for() -> None:
    """The mount inside the palm: what the wrist camera's own clipping range buys, end to end.

    The mount is 50 mm behind the finger midpoint, inside the palm's shell, so at the tier's default 5 mm near plane this
    camera draws that shell's interior — measured, the frame is **0.00/255** there and the brightest pixel in it is 5.
    The mount states a near plane past the shell instead (the ``clipping_range`` the shipped ``wrist`` entry states,
    ``examples/configs/move-cup.yml``, measured in 0.1 mm steps — ``docs/04-hardware`` §13.1), and this is the frame that
    comes back.

    Nothing here edits the stage: the palm is in the scene, which is what keeps it occluding the light. The black that
    remains is the jaws, which straddle any plane past the palm — the tracer draws them whole because it is handed rays
    and has no near limit, and that difference is what the two backends cost this view. The bound is loose on purpose:
    it separates "a picture of the workspace" from "the inside of the palm", which are 6 % and 100 % black.
    """
    pytest.importorskip("isaaclab_ov")
    rgb, depth = _frame(_sensors(("wrist",), renderer=RENDERER_OVRTX))
    assert rgb.shape == (270, 480, 3) and rgb.dtype == np.uint8
    colours = _distinct_colours(rgb)
    assert colours > MIN_DISTINCT_COLOURS, f"the RTX wrist frame drew {colours} colours"
    mean = float(rgb.astype(np.float32).mean())
    assert mean > 1.0, f"the RTX wrist frame is a plane of {mean:.4f}/255, which is the surface the mount is inside"
    black = float((rgb.max(axis=-1) == 0).mean())
    assert black < 0.25, f"{black:.4f} of the RTX wrist frame is black, which is the palm rather than the jaws"
    assert depth is None, "the RTX camera was never asked for depth, so it must not publish a plane"


def test_the_rtx_backend_draws_a_two_view_run_as_two_views() -> None:
    """Wrist and scene at once: one backend the context hands both cameras, and two pictures that are not one picture.

    An ``OVRTXRenderer`` builds its render product, its camera binding and its exported stage for the **first** camera
    that initialises it, and upstream's render context hands one instance to every camera whose ``RendererCfg`` compares
    equal — so before ``deps/ovrtx_renderer.py`` owned this backend, both views were stepped through one product and both
    wrote their pose into one binding. The frame was the right shape and the wrong camera, and nothing raised: the second
    view came back as the first view's picture. That is exactly what the assertion below is about — two views that
    differ, rather than one view twice — and the rest is what says each of them is a picture at all rather than the
    palm's interior or a fill.

    The wrist half is the mount's own near plane doing its job on a *second* render product: at the tier's default 5 mm
    this frame is the inside of the palm, measured at **0.00/255**, so a fan-out that handed the wrist camera the scene
    camera's settings would be black here rather than merely wrong. Both products are in **one** RTX context, which is
    the shape ``deps/ovrtx_renderer.py`` loads — one exported stage, one product and one binding per camera.
    """
    pytest.importorskip("isaaclab_ov")
    frames = _rendered(_sensors(("wrist", "scene"), renderer=RENDERER_OVRTX))
    for view, (rgb, depth) in frames.items():
        frame = rgb[0]
        assert frame.shape == (270, 480, 3) and frame.dtype == np.uint8, view
        assert depth is None, f"the RTX {view} camera was never asked for depth, so it must not publish a plane"
        colours = _distinct_colours(frame)
        assert colours > MIN_DISTINCT_COLOURS, f"the RTX {view} view drew {colours} colours"
        mean = float(frame.astype(np.float32).mean())
        assert mean > 1.0, f"the RTX {view} view is a plane of {mean:.4f}/255"
    wrist, scene = frames["wrist"][0][0], frames["scene"][0][0]
    differing = float((np.abs(wrist.astype(np.int16) - scene.astype(np.int16)).max(axis=-1) > 0).mean())
    assert differing > 0.5, f"only {differing:.4f} of the two frames differ: one camera's picture, drawn twice"
    black = float((wrist.max(axis=-1) == 0).mean())
    assert black < 0.25, f"{black:.4f} of the RTX wrist view is black, so it was not the wrist camera's own near plane"


def test_the_rtx_backend_delivers_a_stated_lens_by_resampling_a_covering_pinhole() -> None:
    """A lens the prim cannot be told about, measured on one render: the fisheye *is* the covering pinhole's resample.

    §11's measurement is that neither RTX path accepts a lens as a statement on the camera prim, and what this file
    measures is that it does not have to: ``ovrtx`` draws the widest-field pinhole that contains the mount's frame and
    the frame is delivered through the mount's lens (``docs/04-hardware`` §12). The instrument needs no marker in the
    scene, because the claim makes its own control — the **same camera prim** is read twice, out of **one** render:

    * once as the frame the prim drew, which is a centred ideal pinhole and is therefore a lens the prim states exactly:
      ``camera_cfg`` authored the mount's covering pinhole, no plan has touched this buffer, and it is handed over as
      drawn (``hardware.sensors.camera.prim_frame``);
    * and once as the frame the mount's lens is handed, which is that same render gathered through the fisheye by
      ``install_resample``.

    So the frame the prim drew is the source *by construction*, and reprojecting it into the fisheye has to give the
    delivered frame — which holds only if the map on the render path *is* the map a re-projection of a recording uses,
    and both are ``hardware.sensors.lens.pixel_map``. Measured on this box, one seed-7 step, one environment:

    | | mean | 95th | worst | pixels differing by >8 |
    |---|---|---|---|---|
    | delivered fisheye against the re-projection of the same render | **0.081** | 1.0 | 1 | **0** |
    | delivered fisheye against the frame the prim drew | 3.013 | 19.0 | 135-137 | **7,772-7,776** |

    The rows are runs of this test on this box; the means move in their third decimal between runs because the frame they
    are computed on does, and the *counts* do not.

    **Both rows are one render's pixels, and that is what makes the second a statement about the lens rather than about
    the renderer.** This backend does not draw the same scene twice: one scene built repeatedly inside a single process
    comes back with some frames differing by a few counts of 255 on a few hundred pixels, and the movement grows with
    the load the rest of the suite puts on the device. A source frame taken from a *second* build therefore carries that
    movement into the comparison — and the delivered frame is a gather of the covering pinhole, which **magnifies** what
    it carries by the ratio of the two lenses, so a few hundred moved source pixels become thousands. That is what read
    past its bound here under a schedule the rest of the suite was free to change, and the answer is to measure the map
    on the render it was applied to rather than to widen a bound on noise.

    The first row is tight because the device gather rounds each channel once where the host path keeps floats; the
    remaining disagreement is a single ``uint8`` step. The dark content's own radius says the same thing in the
    geometry: it sits at a mean of **18.47** px in the covering pinhole and **38.45** in the delivered frame.
    """
    pytest.importorskip("isaaclab_ov")
    fisheye = LensModel.from_fov(MODE_FISHEYE_EQUIDISTANT, FISHEYE_FOV_DEG, width=480, height=270)
    cover = covering_pinhole(fisheye)
    # The covering pinhole is what the fisheye's own prim carries, so the drawn frame is the source by construction.
    assert cover.focal_px == pytest.approx(106.58, abs=0.01)

    delivered, drawn, _ = _lens_render()

    assert delivered.shape == drawn.shape == (270, 480, 3)
    assert _distinct_colours(delivered) > MIN_DISTINCT_COLOURS, "the re-lensed frame is a picture of the scene"

    # The lens landed: the frame is not the pinhole it was drawn through.
    pinhole = np.abs(delivered.astype(np.int16) - drawn.astype(np.int16)).max(axis=-1)
    moved = int((pinhole > 8).sum())
    assert moved > 1000, f"only {moved} pixels moved, so the stated lens was not delivered"

    # ... and it is the *right* frame: the map on the render path is the one a re-projection of the same render uses.
    error = np.abs(reproject(drawn, cover, fisheye).astype(np.int16) - delivered.astype(np.int16)).max(axis=-1)
    spread = int((error > 8).sum())
    print(
        f"[lens] the lens moved {moved} px, mean {pinhole.mean():.4f}, 95th {np.percentile(pinhole, 95):.1f}, "
        f"worst {int(pinhole.max())}; the re-projection and the render path differ by over 8 of 255 on {spread} px, "
        f"mean {error.mean():.4f}, 95th {np.percentile(error, 95):.1f}, worst {int(error.max())}"
    )
    assert float(error.mean()) < 1.0, f"the re-projection and the render path disagree by {error.mean():.4f} of 255"
    assert float(np.percentile(error, 95)) <= 3.0, f"the 95th percentile of the disagreement is {np.percentile(error, 95):.1f}"
    # **The disagreement is an area and not a pixel, and that is a measurement rather than a preference.** The lens's own
    # two routes differ by one rasterised edge — the *worst* pixel of the right pair reads a single ``uint8`` step where
    # the covering pinhole's reads **137** — so the extreme cannot separate them. The count can: measured, the routes
    # differ by more than 8 of 255 on **0** pixels, against the covering pinhole's own movement, which is ``moved`` here
    # and is a twentieth of nothing rather than a bound on noise.
    assert spread < SPREAD_PX, (
        f"the re-projection and the render path disagree by more than 8 of 255 on {spread} pixels (worst "
        f"{int(error.max())}), against the {SPREAD_PX} this bound allows and the {moved} the covering pinhole moves: a "
        f"frame that is not this lens's map is the pinhole's, and that is an area"
    )
    # And no pixel of the fisheye is uncovered: the covering pinhole contains the whole frame, which is why the delivered
    # frame has no black rim it did not ask for.
    assert int((~pixel_map(cover, fisheye)[2]).sum()) == 0


def test_reading_a_resampled_frame_twice_delivers_the_same_picture() -> None:
    """The renderer's frame is read and never written, so a second read is the same resample and not a second one.

    ``frame_buffer`` reads a frame that is already due without re-rendering it, so a caller that reads twice — a
    diagnostic that measures a frame and *then* keeps it, a tool that wants both the buffer and the host copy — would
    resample an already-resampled picture if the gather wrote back over its own source. It does not: the delivered frame
    lives in a scratch buffer of this tier's own (``hardware.sensors.camera._resample_lens``).

    Both reads are of the render the case above measures, and that is the same statement rather than a shortcut: two
    builds of one scene come back differing by a few counts of 255 (see ``SPREAD_PX``), so a second build would put that
    movement into a claim about *reading* one frame twice.
    """
    pytest.importorskip("isaaclab_ov")
    first, _, second = _lens_render()
    differing = int((np.abs(first.astype(np.int16) - second.astype(np.int16)).max(axis=-1) > 0).sum())
    assert differing == 0, f"reading one rendered frame twice moved {differing} pixels of it"
