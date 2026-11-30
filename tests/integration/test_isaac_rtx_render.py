"""The third backend on the task's own scene, which needs an *application* rather than a wheel.

`tests/hardware/test_renderers.py` holds the tier's rules without a GPU and without an app. This file holds the
measurements those rules are stated about, and it is the only file in the suite that can produce them: ``isaac_rtx``
draws through a running Isaac Sim app, so **every test here returns early unless this process is inside one**. That is
not a skip of convenience — nothing else in the suite starts an app, and an app takes minutes and a device — so this
file's real carrier is the invocation it documents::

    python tools/run_task.py --task-config <a config naming renderer: isaac_rtx> --mode smoke --controller zero

which is started again inside the app by its own task config (``deps.app``) and passes ``--video`` frames through the
same sensor path these tests read. The numbers in ``docs/04-hardware`` §10.3 were taken both ways.

Two scenes at most, one frame each, because a Newton scene under an app is ~2 minutes and this stack keeps one live
simulation per process (``docs/01-dependencies`` §11).
"""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")
wp = pytest.importorskip("warp")
pytest.importorskip("isaaclab")

from assets.cache import CacheStatus, verify_asset  # noqa: E402
from assets.manifest import get_spec  # noqa: E402
from deps.app import app_running  # noqa: E402
from hardware.sensors.camera import CAMERA_KIND, frames_from_sensor  # noqa: E402
from hardware.sensors.renderers import RENDERER_ISAAC_SIM  # noqa: E402
from runtime.cfg import InstanceCfg  # noqa: E402
from tasks.appearance import (  # noqa: E402
    AppearanceCfg,
    LightCfg,
    LightDrawCfg,
    LightingCfg,
)
from tasks.cfg import SensorsCfg  # noqa: E402
from tasks.config_file import load_task_config  # noqa: E402
from tasks.move_cup.cfg import MoveCupPlayCfg  # noqa: E402
from tasks.move_cup.env import MoveCupEnv  # noqa: E402

pytestmark = pytest.mark.slow

MIN_DISTINCT_COLOURS = 8
"""How many colours a frame of this scene must hold to be a picture of it rather than a fill [-] ``-``.

The same bound the other backends' frames are held to: the constant frame this project once recorded as a broken
renderer held **one**, measured frames hold hundreds, and the separation is two orders of magnitude
(``tests/integration/test_renderer_backends.py``).
"""

SHEET = "examples/configs/move-cup.yml"
"""The shipped task sheet, which is the one place a camera is defined (`docs/02-tasks` §13)."""


def _wrist_near_plane_m() -> float:
    """Returns the near plane the shipped ``wrist`` entry states [m], which its camera prim is authored with.

    Read off the sheet rather than restated here: the mount is data (`docs/02-tasks` §13), so a literal 0.0574 in this
    file would be a second home for the number the file exists to measure (`docs/04-hardware` §13.1).
    """
    return float(load_task_config(SHEET).sensors.entry("wrist").clipping_range[0])


def _sensors(views: tuple[str, ...], *, renderer: str = RENDERER_ISAAC_SIM) -> SensorsCfg:
    """Returns the sensor block this file builds: the sheet's entries, narrowed to the views it names.

    The mount is **data** in the sheet — the same numbers ``docs/04-hardware`` §13.1 records — so this file states no
    camera of its own. Neither camera is **observed** — the sheet states no role on either, and this file measures what a
    backend *draws*, not what the MDP is handed. Every non-camera entry is kept, because the contact sensors are the
    MDP's own gripper signal and a run that dropped them would not step at all.
    """
    sheet = load_task_config(SHEET).sensors
    others = tuple(entry for entry in sheet.entries if entry.kind != CAMERA_KIND.name)
    cameras = tuple(sheet.entry(view) for view in views)
    return SensorsCfg(entries=(*others, *cameras), renderer=renderer)


def _requires_app_and_assets() -> None:
    """Returns early unless this process is inside an app and the robot asset set is present."""
    if not app_running():
        pytest.skip("the isaac_rtx backend draws inside a running Isaac Sim app (deps.app)")
    if not wp.get_cuda_devices():
        pytest.skip("needs a CUDA device")
    status, _ = verify_asset(get_spec("franka_panda"))
    if status is not CacheStatus.COMPLETE:
        pytest.skip(f"asset set franka_panda is {status.value}; run: python -m assets fetch franka_panda")


def _frames(sensors: SensorsCfg) -> dict[str, tuple[np.ndarray, np.ndarray | None]]:
    """Builds the play scene with the block's cameras, steps once, and returns one ``(rgb, depth)`` per view."""
    _requires_app_and_assets()
    cfg = MoveCupPlayCfg(sensors=sensors)
    InstanceCfg(num_envs=1).apply(cfg)
    env = MoveCupEnv(cfg)
    try:
        action = torch.zeros((env.num_envs, env.action_manager.total_action_dim), device=env.device)
        action[:, -1] = 1.0
        env.step(action)
        return {view: frames_from_sensor(env.scene[f"camera_{view}"]) for view in sensors.views}
    finally:
        env.close()


def _distinct(frame: np.ndarray) -> int:
    """Returns how many distinct colours a frame holds [-]."""
    return int(np.unique(frame.reshape(-1, 3), axis=0).shape[0])


def test_the_app_backed_backend_draws_the_scene_with_a_depth_plane() -> None:
    """The pair ``ovrtx`` cannot produce: a shaded frame *and* a plane with real distances in it.

    ``ovrtx`` resolves one render var per render product, which is why a depth request there is refused rather than
    recorded as zeros. This backend attaches one annotator per requested kind, so the tier publishes the tracer's own
    pair for it and the plane is real. Measured on this box: the scene view holds **2378** distinct colours at a mean of
    **217.29/255**, and its depth plane starts at **1.4277 m**.

    The miss value is asserted as ``inf`` rather than as the tracer's ``0.0`` m sentinel, because that is what the
    backend returns by default (``IsaacRtxRendererCfg.depth_clipping_behavior`` is ``"none"``) — a difference a reader
    of a depth statistic has to know about.
    """
    rgb, depth = _frames(_sensors(("scene",)))["scene"]
    frame = rgb[0]
    assert frame.shape == (270, 480, 3) and frame.dtype == np.uint8
    assert _distinct(frame) > MIN_DISTINCT_COLOURS
    assert depth is not None, "this backend was asked for depth and produces it"
    plane = depth[0]
    assert plane.shape == (270, 480)
    assert float(plane.min()) > 0.0 and np.isfinite(plane.min())
    assert np.isinf(plane).any(), "a camera looking at this room misses somewhere, and a miss is inf here"


def test_the_wrist_view_starts_where_its_mount_says_it_does() -> None:
    """The mount's own near plane, read back off the frame: the number the mount declares is the number the app draws.

    The wrist mount sits inside the palm and states the sheet's own near plane (its ``clipping_range``, 57.4 mm in
    ``examples/configs/move-cup.yml``), authored onto the camera prim. A backend that reads that prim therefore cannot
    render anything nearer than it, so the plane's minimum is the mount's own number — which is the check that the prim
    is what the app is drawing through, rather than a coincidence.
    """
    rgb, depth = _frames(_sensors(("wrist",)))["wrist"]
    assert _distinct(rgb[0]) > MIN_DISTINCT_COLOURS
    assert depth is not None
    assert float(depth[0].min()) == pytest.approx(_wrist_near_plane_m(), abs=1e-4)


def test_two_views_on_one_backend_are_two_pictures() -> None:
    """One ``IsaacRtxRenderer`` serves both cameras and draws each from its own prim — not one picture twice.

    Unlike ``ovrtx``, this backend needs no front of this tier's: it makes a render product per ``create_render_data``
    call, so one instance shared by two cameras is two products rather than one. The assertion is the same one the other
    RTX backend is held to — the two frames differ almost everywhere — and it is what a run with two views relies on.
    """
    frames = _frames(_sensors(("wrist", "scene")))
    for view, (rgb, depth) in frames.items():
        assert rgb[0].shape == (270, 480, 3), view
        assert _distinct(rgb[0]) > MIN_DISTINCT_COLOURS, view
        assert depth is not None, view
    wrist, scene = frames["wrist"][0][0], frames["scene"][0][0]
    differing = float((np.abs(wrist.astype(np.int16) - scene.astype(np.int16)).max(axis=-1) > 0).mean())
    assert differing > 0.5, f"only {differing:.4f} of the two frames differ: one camera's picture, drawn twice"


def test_the_rig_the_scene_built_is_what_lights_the_frame_and_a_paint_lands_on_it() -> None:
    """A rig drawn into the stage, and the one thing that makes it a *scene* entity rather than a reset's work.

    A light prim has to exist before the camera sensor creates its render product, which is why a rig is spawned with
    the scene (``tasks.kit.bind_appearance``) and why an episode's draw only changes attributes on it: authoring a light
    *after* the environment exists does not reach the frame, measured here — with the scene's own dome already off at
    the rig's own level, a ``DistantLight`` at intensity 30000 moves the frame's mean by **0.26** of 255, where the rig
    the scene built lights it to a mean of **65.10**. The paint is the other half, and it is written *by the draw* rather
    than by the scene: ``write_paint`` on the cup's own gprim puts **172** magenta pixels in a frame that had **0**,
    which is the measurement behind ``hardware.sensors.stage_appearance``'s claim that paint and geometry reach the
    renderer whenever they are written, where a light has to be there from the start.
    """
    _requires_app_and_assets()
    from hardware.sensors.appearance import PaintState
    from hardware.sensors.stage_appearance import (
        STAGE_DOME_PATH,
        STAGE_LIGHT_LEVEL,
        stage_surfaces,
        write_paint,
    )
    from isaaclab.sim.utils import get_current_stage

    cfg = MoveCupPlayCfg(
        sensors=_sensors(("scene",)),
        appearance=AppearanceCfg(
            lighting=LightingCfg(enabled=True, lights={"key": LightCfg(draw=LightDrawCfg(chance=1.0))})
        ),
    )
    InstanceCfg(num_envs=1).apply(cfg)
    env = MoveCupEnv(cfg)
    try:
        action = torch.zeros((env.num_envs, env.action_manager.total_action_dim), device=env.device)
        action[:, -1] = 1.0

        def frame() -> np.ndarray:
            env.step(action)
            return frames_from_sensor(env.scene["camera_scene"])[0][0]

        lit = frame()
        stage = get_current_stage()
        key = stage.GetPrimAtPath("/World/Appearance/key")
        dome = stage.GetPrimAtPath(STAGE_DOME_PATH)
        assert key.IsValid() and key.GetTypeName() == "DistantLight", "a rig is a scene entity (bind_appearance)"
        assert float(key.GetAttribute("inputs:intensity").Get()) == STAGE_LIGHT_LEVEL["directional"]
        assert float(dome.GetAttribute("inputs:intensity").Get()) == 0.0, "a rig replaces the scene's own light"
        assert 40.0 < float(lit.mean()) < 100.0, "the rig's own light is what lights this frame; the dome is off"

        # The load-bearing measurement: a light authored *now* is not in the frame, because the renderer's light list was
        # built with the render product.
        from pxr import UsdLux

        UsdLux.DistantLight.Define(stage, "/World/late_key").CreateIntensityAttr(30000.0)
        late = frame()
        assert abs(float(late.mean()) - float(lit.mean())) < 1.0, (
            f"a light authored after the scene moved the frame by {abs(float(late.mean()) - float(lit.mean())):.2f} of "
            f"255: it is not in the renderer's light list, which is why a rig is spawned with the scene"
        )

        # The paint, written where a draw writes it: a primvar on the cup's own gprim. Measured with the scene's own
        # light back on — what a cup's pixels *read* is a function of the light on it, and this frame is otherwise lit by
        # one directional light — and after a few frames, because the renderer accumulates: a material changed on one
        # frame is only partly in the next one.
        dome.GetAttribute("inputs:intensity").Set(1500.0)
        for _ in range(3):
            before = frame()
        rows = stage_surfaces(stage)
        cup = next(row for row in rows if "Cup_" in row.label)
        write_paint(
            stage,
            [PaintState(index=cup.index, colour=(1.0, 0.0, 1.0))],
            {row.index: row.label for row in rows},
        )
        for _ in range(3):
            painted = frame()
        was, now = _magenta(before), _magenta(painted)
        assert now > was + 50, f"painting a cup put {now} magenta px in the frame against {was} before"
    finally:
        env.close()


def _magenta(frame: np.ndarray, tol: int = 40) -> int:
    """Returns how many pixels of a frame are strongly magenta [-], which is a paint's own signature."""
    values = frame.astype(np.int16)
    red, green, blue = values[:, :, 0], values[:, :, 1], values[:, :, 2]
    return int(((red > 100) & (blue > 100) & (green < np.minimum(red, blue) - tol)).sum())
