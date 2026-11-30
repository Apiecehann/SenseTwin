"""Choosing a renderer at the task level, per camera, and the statements a backend cannot take.

The camera tier carries three backends (``docs/04-hardware`` §10) and a run names one **per camera**: the block's
``sensors.renderer`` is what an entry that names none renders with, and an entry's own ``renderer`` wins for itself — so
one run may draw one view with the tracer and another with the RTX backend, in one process. What is tested here is the
*pair* — a lens or an appearance beside a backend that cannot draw it — because each of those is legal on its own and
only the combination is a statement that would never land. Every refusal happens while the config is being built, so a
run hears about them before a scene exists rather than after a frame comes out wrong — and each refusal names the
**camera** it is about, because which backend a camera has is now a per-entry fact.

**The cameras are the sheet's entries.** The tier carries no camera, so a test that wants one reads it from the shipped
sheet (``examples/configs/move-cup.yml``, the one home of the two measured mounts) and, where it wants a different
camera, replaces the field that differs (``dataclasses.replace``) rather than restating a mount here. The run-wide
``sensors.projection``/``sensors.fov_deg`` are the other scope, and they reach a camera only when its own entry leaves
those fields unstated — which is what the re-lens cases below state.

Two things are deliberately *not* refusals. The wrist view is not one: the mount sits inside the palm, which is a fact
about the *mount*, and it answers it with the near plane its own entry states (``0.0574`` m; ``docs/04-hardware`` §13.1).
And a second view is not one either: an RTX render product draws one camera, which is answered by the backend giving
each camera a product of its own inside the run's one context (``deps.ovrtx_renderer``), so a pair of views is built
here rather than refused. That the pair then *renders* is measured in ``tests/integration/test_renderer_backends.py``.

**The refusals are measured on every machine and only the builds are not.** ``ovrtx`` is a rendering path a machine
chooses (``docs/01-dependencies`` §11), so a test that builds the task *with* that backend skips where the path was
never installed, while a refusal — a lens, an appearance, a name the tier does not know, a name whose runtime is absent
— happens before any backend is built and is asserted everywhere. The path the backend needs is asked of the config and
not of a built scene for the same reason.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

pytest.importorskip("warp")
pytest.importorskip("isaaclab")

from deps.app import app_running  # noqa: E402
from hardware.sensors.camera import CAMERA_CLIPPING_RANGE  # noqa: E402
from hardware.sensors.kinds import SensorCfg  # noqa: E402
from hardware.sensors.lens import MODE_FISHEYE_EQUIDISTANT, MODE_PERSPECTIVE, LensModel, covering_pinhole  # noqa: E402
from hardware.sensors.renderers import (  # noqa: E402
    APPEARANCE_STAGE,
    APPEARANCE_TRACER,
    LENS_NONE,
    LENS_RESAMPLE,
    RENDERER_ISAAC_SIM,
    RENDERER_NEWTON_WARP,
    RENDERER_OVRTX,
    renderer_spec,
)
from tasks.appearance import AppearanceCfg, SkyCfg  # noqa: E402
from tasks.cfg import SensorsCfg  # noqa: E402
from tasks.config_file import load_task_config  # noqa: E402
from tasks.move_cup.cfg import MoveCupPlayCfg  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
SHEET = REPO_ROOT / "examples" / "configs" / "move-cup.yml"


def _shipped(view: str) -> SensorCfg:
    """Returns one of the two measured camera entries the shipped sheet states.

    The sheet is the one home of those numbers, so a case here states no mount of its own: it reads the entry and
    replaces the field it wants to differ.
    """
    return next(entry for entry in load_task_config(SHEET).sensors.camera_entries() if entry.name == view)


def _play(view: str = "wrist", *, entries: tuple[SensorCfg, ...] | None = None, **block) -> MoveCupPlayCfg:
    """Builds the play config carrying the shipped entry for one view, so a scene-level result can be read off it."""
    if entries is None:
        entries = (_shipped(view),)
    return MoveCupPlayCfg(sensors=SensorsCfg(entries=entries, **block))


def _play_views(views: tuple[str, ...], **block) -> MoveCupPlayCfg:
    """Builds the play config with the shipped entries in the order given, which is the panel order of a two-view run."""
    return MoveCupPlayCfg(sensors=SensorsCfg(entries=tuple(_shipped(view) for view in views), **block))


def test_a_task_renders_through_the_warp_tracer_unless_it_names_another() -> None:
    cfg = _play()
    assert cfg.sensors.renderer == RENDERER_NEWTON_WARP
    assert cfg.sensors.renderer_backend().name == RENDERER_NEWTON_WARP
    assert cfg.scene.camera_wrist.renderer_cfg.renderer_type == RENDERER_NEWTON_WARP
    assert cfg.scene.camera_wrist.data_types == ["rgb", "depth"]


def test_a_task_can_ask_for_the_rtx_backend() -> None:
    """The whole feature, at the level a run states it: one name, and the camera is built with that backend.

    The data types follow the backend rather than being repeated: naming the RTX renderer is what asks for colour
    alone, because asking it for depth as well is the combination refused below. It builds that backend, so a machine
    that never installed its path skips this rather than being told its choice is a failure.
    """
    pytest.importorskip("isaaclab_ov")
    cfg = _play("scene", renderer=RENDERER_OVRTX)
    assert cfg.sensors.renderer_backend().name == RENDERER_OVRTX
    assert cfg.sensors.renderer_backend().takes_rays is False
    assert cfg.scene.camera_scene.renderer_cfg.renderer_type == RENDERER_OVRTX
    assert cfg.scene.camera_scene.data_types == ["rgb"]


def test_the_two_views_are_both_built_on_the_rtx_backend() -> None:
    """A pair of views is what this backend carries, in either order.

    An ``OVRTXRenderer`` builds its render product and its camera binding for the *first* camera that initialises it,
    and upstream's render context hands that single instance to every camera whose config compares equal — so the second
    view used to be drawn at its own pose through the first one's lens, and nothing raised. The class this tier supplies
    for the name loads one stage with a render product per camera instead (``deps.ovrtx_renderer``), so both views are
    built and each is a camera of its own. What the pair costs — one context and one exported stage, with a product and
    a binding per camera — is the backend's business rather than this config's, and that both then render is
    ``tests/integration/test_renderer_backends.py``.
    """
    pytest.importorskip("isaaclab_ov")
    for views in (("wrist", "scene"), ("scene", "wrist")):
        cfg = _play_views(views, renderer=RENDERER_OVRTX)
        wrist, scene = cfg.scene.camera_wrist, cfg.scene.camera_scene
        assert wrist is not None and scene is not None, f"both views build, in the order {views}"
        assert wrist.prim_path.endswith("Camera_wrist")
        assert scene.prim_path.endswith("Camera_scene")
        assert wrist.renderer_cfg == scene.renderer_cfg, "one backend instance is handed both, which is why it fans out"
        assert wrist.spawn.clipping_range == pytest.approx((0.0574, 1000.0)), (
            "the wrist entry's own near plane: the lens sits inside the palm's collision hull"
        )
        assert scene.spawn.clipping_range == pytest.approx(CAMERA_CLIPPING_RANGE), "and each keeps its own near plane"


def test_the_wrist_view_beside_the_rtx_backend_is_built_with_the_mounts_own_near_plane() -> None:
    """The mount inside the palm is the case that near plane exists for, and it is a single camera, so it is built.

    ``ovrtx`` draws the stage, so at the tier's default 5 mm this camera would see the palm's inner wall — an unlit
    interior, measured at **0.00/255**. The answer is the range the entry itself states, which clears the shell without
    taking the body out of the scene: the palm still occludes the light, which is what a run that removed it got wrong.
    """
    pytest.importorskip("isaaclab_ov")
    cfg = _play("wrist", renderer=RENDERER_OVRTX)
    assert cfg.scene.camera_wrist.renderer_cfg.renderer_type == RENDERER_OVRTX
    assert cfg.scene.camera_wrist.data_types == ["rgb"]
    assert cfg.scene.camera_wrist.spawn.clipping_range == pytest.approx((0.0574, 1000.0))
    assert getattr(cfg.scene, "camera_scene", None) is None, (
        "the block states one camera here, so the other is never written"
    )


def test_the_tracer_takes_the_same_two_views_the_rtx_backend_does() -> None:
    """Two views are the tier's usual shape and not an RTX exception: the default backend draws both, wrist included."""
    cfg = _play_views(("wrist", "scene"))
    assert cfg.sensors.renderer_backend().takes_rays is True
    assert cfg.scene.camera_wrist.prim_path.endswith("Camera_wrist")
    assert cfg.scene.camera_scene is not None


def test_a_re_lens_beside_the_rtx_backend_is_a_covering_pinhole_the_frame_is_resampled_out_of() -> None:
    """A lens the prim cannot be *told* is delivered as the pixels it draws, and the prim says so.

    §11's measurement is that neither RTX path accepts a lens as a statement on the camera prim; what a renderer can be
    given is the picture it draws, so ``ovrtx`` renders the widest-field pinhole that contains the mount's frame and the
    frame is moved into the mount's lens where it is read (``docs/04-hardware`` §12). Read off the config: the prim's
    own focal ratio is the covering pinhole's rather than the mount's, and it is *shorter* than the lens asked for, which
    is what "wider field" means. A depth request is still refused, so nothing about the backend's output kinds moved.

    The lens is stated **run-wide** — the block's ``projection``/``fov_deg`` — and the entry is the shipped one with its
    own two lens fields cleared, because an entry that states a lens is the one that wins for its camera alone.
    """
    pytest.importorskip("isaaclab_ov")
    scene = replace(_shipped("scene"), projection=None, fov_deg=None)
    cfg = _play(
        "scene",
        entries=(scene,),
        renderer=RENDERER_OVRTX,
        projection="fisheye_equidistant",
        fov_deg=120.0,
    )
    mount = cfg.sensors.resolved_mounts()[0]
    cover = covering_pinhole(mount.lens)
    spawn = cfg.scene.camera_scene.spawn
    authored = float(spawn.focal_length) / float(spawn.horizontal_aperture) * mount.width
    assert authored == pytest.approx(cover.focal_px, rel=1e-9)
    assert mount.lens.focal_px == pytest.approx(229.18, abs=0.01), "the lens asked for is the fisheye's own scale"
    assert authored < mount.lens.focal_px, "and the prim is a shorter, wider pinhole than it"
    assert cfg.scene.camera_scene.data_types == ["rgb"], "a stated lens changes no output kind"


def test_a_per_view_lens_beside_the_rtx_backend_takes_the_same_route() -> None:
    """The per-entry route is the same statement, so it is honoured in the same place and reaches the same prim."""
    pytest.importorskip("isaaclab_ov")
    cfg = _play(
        "scene",
        entries=(replace(_shipped("scene"), projection="fisheye_equidistant", fov_deg=90.0),),
        renderer=RENDERER_OVRTX,
    )
    mount = cfg.sensors.resolved_mounts()[0]
    spawn = cfg.scene.camera_scene.spawn
    authored = float(spawn.focal_length) / float(spawn.horizontal_aperture) * 480
    assert mount.lens == _lens(90.0), "the entry's own lens is the one the mount resolves to"
    assert authored == pytest.approx(covering_pinhole(_lens(90.0)).focal_px, rel=1e-9)
    assert authored < _lens(90.0).focal_px


def _lens(fov_deg: float) -> LensModel:
    """Returns the equidistant fisheye of a horizontal field of view the tier's own grid would carry."""
    return LensModel.from_fov("fisheye_equidistant", fov_deg, width=480, height=270)


def test_a_lens_wider_than_a_covering_pinhole_can_carry_is_refused_with_both_angles() -> None:
    """Where the route stops, and the message names the camera as well as the two angles.

    The tier's own ``--fov 180`` example is past it at this 16:9 grid: a 180-degree equidistant fisheye reaches
    **103.26** deg at its corners and the cap is 75, so the run hears the number it asked for, the number that would be
    needed and which camera it is about — rather than a frame with a black rim or a magnified centre.
    """
    pytest.importorskip("isaaclab_ov")
    scene = replace(_shipped("scene"), projection=None, fov_deg=None)
    with pytest.raises(ValueError, match="camera 'scene'") as refused:
        _play(
            "scene",
            entries=(scene,),
            renderer=RENDERER_OVRTX,
            projection="fisheye_equidistant",
            fov_deg=180.0,
        )
    assert "103.26 deg from the optical axis" in str(refused.value)
    assert "150 degrees" in str(refused.value)


def test_a_lens_the_app_backed_backend_cannot_be_given_is_still_refused() -> None:
    """The one backend whose spec names no lens route: resampling its frame is a measurement that has not been taken.

    ``isaac_rtx`` reads the camera prim *and* fills a depth plane, so it is not ``ovrtx`` with a different runtime and
    the refusal is the table's answer rather than this config's (``docs/04-hardware`` §11, §12).
    """
    assert renderer_spec(RENDERER_ISAAC_SIM).lens == LENS_NONE
    assert renderer_spec(RENDERER_OVRTX).lens == LENS_RESAMPLE


def test_the_backend_a_task_names_is_the_rendering_path_it_needs_installed() -> None:
    """The task's word and the machine's flag are the same word, and this is the method that says so.

    ``renderer: ovrtx`` is a choice a *run* states; ``--renderers ovrtx`` is one a machine states. A run hands this to
    the dependency seam before it builds anything, so the path it is about to draw with is the path the seam judges and
    repairs (`docs/01-dependencies` §11). The tracer names none, because its runtime rides with the stack — which is
    what leaves a Warp run's answer to the machine. Asked of the config rather than of a built task, so a machine that
    never installed the RTX path still measures the joining word: this method reads the spec and builds nothing.
    """
    assert SensorsCfg(entries=(_shipped("scene"),), renderer=RENDERER_OVRTX).renderer_paths() == ("ovrtx",)
    assert _play("scene").sensors.renderer_paths() == (), "the default backend is the tracer, which names no path"


def test_a_camera_entry_may_name_its_own_backend() -> None:
    """The whole per-camera feature, at the level a run states it: two entries, two backends, one process.

    ``renderer`` is a field of the *entry* like ``projection`` is, so the block's ``renderer`` is the default an entry
    overrides for itself rather than the run's single answer. Read off the config: each camera is built with the backend
    its own entry named, and the output kinds follow that backend rather than the block's — the tracer publishes the
    pair, the RTX library one kind. It builds the RTX backend, so a machine that never installed its path skips this
    rather than being told its choice is a failure.
    """
    pytest.importorskip("isaaclab_ov")
    cfg = _play(
        entries=(
            replace(_shipped("wrist"), renderer=RENDERER_NEWTON_WARP),
            replace(_shipped("scene"), renderer=RENDERER_OVRTX),
        )
    )
    assert cfg.sensors.renderer == RENDERER_NEWTON_WARP, "the block's own default is a statement and is not overwritten"
    assert cfg.sensors.backend_of("wrist").name == RENDERER_NEWTON_WARP
    assert cfg.sensors.backend_of("scene").name == RENDERER_OVRTX
    assert cfg.scene.camera_wrist.renderer_cfg.renderer_type == RENDERER_NEWTON_WARP
    assert cfg.scene.camera_scene.renderer_cfg.renderer_type == RENDERER_OVRTX
    assert cfg.scene.camera_wrist.data_types == ["rgb", "depth"], "the tracer's own pair"
    assert cfg.scene.camera_scene.data_types == ["rgb"], "and the RTX backend's single kind"
    assert tuple(spec.name for spec in cfg.sensors.renderer_backends()) == (RENDERER_NEWTON_WARP, RENDERER_OVRTX), (
        "the distinct backends, in panel order"
    )
    assert cfg.sensors.renderer_paths() == ("ovrtx",), (
        "the seam is told the path one of the cameras draws with, and not the tracer's, which is the stack's"
    )


def test_a_camera_that_names_no_backend_renders_with_the_blocks() -> None:
    """The fallback and the override are one rule: the run-wide statement is what an entry that says nothing keeps.

    Both directions, because the two are the same resolution and a block that could not be overridden would be the old
    single-backend field with a new name.
    """
    pytest.importorskip("isaaclab_ov")
    entries = (
        replace(_shipped("wrist"), renderer=RENDERER_NEWTON_WARP),
        _shipped("scene"),
    )
    cfg = _play(entries=entries, renderer=RENDERER_OVRTX)
    assert cfg.sensors.backend_of("wrist").name == RENDERER_NEWTON_WARP, "the entry's own wins for the entry"
    assert cfg.sensors.backend_of("scene").name == RENDERER_OVRTX, "and the block's is what a camera that names none gets"
    assert cfg.scene.camera_scene.renderer_cfg.renderer_type == RENDERER_OVRTX
    assert cfg.scene.camera_wrist.renderer_cfg.renderer_type == RENDERER_NEWTON_WARP
    assert cfg.sensors.views_drawing(APPEARANCE_TRACER) == ("wrist",), "the appearance mechanism the tracer reads"
    assert cfg.sensors.views_drawing(APPEARANCE_STAGE) == ("scene",)
    assert cfg.sensors.views_without_appearance() == ()


def test_a_camera_that_names_a_backend_the_tier_does_not_know_is_refused_by_camera() -> None:
    """A misspelt backend on one entry is refused where that camera is stated, and the message names the camera.

    The block's own name is refused by the same lookup, so a typo is never a camera that quietly falls back on the
    default: which of the two a run meant is not something a reader of the frames could recover.
    """
    with pytest.raises(ValueError, match="camera 'scene': unknown renderer 'newton_warpx'"):
        _play(entries=(replace(_shipped("scene"), renderer="newton_warpx"),))


def test_a_lens_one_backend_cannot_take_is_refused_for_that_camera_alone() -> None:
    """§11's refusal, per camera: the same fisheye draws on one view and is refused for the app-backed one.

    The tracer is handed the mount's rays, so any of the lens' eight projections renders natively there; ``isaac_rtx``
    reads the camera prim, which can state a focal length over an aperture and nothing else, and the run-wide lens
    statement therefore lands on the camera whose entry left those fields out. That is the whole difference the
    per-camera backend makes to this refusal: it is now about a camera rather than about the run, so the tracer's own
    fisheye beside it is not a statement anybody has to drop.
    """
    if app_running():
        # Inside the app the app-backed camera builds, so the pair this test contrasts cannot be built here.
        return
    fisheye = replace(_shipped("wrist"), projection=MODE_FISHEYE_EQUIDISTANT, fov_deg=120.0)
    tracer = _play(entries=(fisheye,))
    assert tracer.scene.camera_wrist is not None, "the tracer draws the mount's own lens, fisheye included"
    bare = replace(_shipped("scene"), projection=None, fov_deg=None, renderer=RENDERER_ISAAC_SIM)
    with pytest.raises(ValueError, match="camera 'scene' renders with 'isaac_rtx'"):
        _play(entries=(fisheye, bare), projection=MODE_PERSPECTIVE, fov_deg=58.109208)


def test_ovrtx_routes_stated_appearance_to_the_stage() -> None:
    pytest.importorskip("isaaclab_ov")
    cfg = MoveCupPlayCfg(
        sensors=SensorsCfg(entries=(_shipped("scene"),), renderer=RENDERER_OVRTX),
        appearance=AppearanceCfg(sky=SkyCfg()),
    )
    assert cfg.sensors.views_drawing(APPEARANCE_STAGE) == ("scene",)
    assert cfg.sensors.views_without_appearance() == ()


def test_mixed_cameras_name_both_appearance_mechanisms() -> None:
    pytest.importorskip("isaaclab_ov")
    cfg = MoveCupPlayCfg(
        sensors=SensorsCfg(
            entries=(_shipped("wrist"), replace(_shipped("scene"), renderer=RENDERER_OVRTX)),
        ),
        appearance=AppearanceCfg(sky=SkyCfg()),
    )
    assert cfg.sensors.views_drawing(APPEARANCE_TRACER) == ("wrist",)
    assert cfg.sensors.views_drawing(APPEARANCE_STAGE) == ("scene",)
    assert cfg.sensors.views_without_appearance() == ()


def test_backend_without_appearance_still_refuses_a_stated_sky(monkeypatch) -> None:
    from hardware.sensors.renderers import RENDERERS, APPEARANCE_NONE
    monkeypatch.setitem(RENDERERS, RENDERER_OVRTX,
                        replace(renderer_spec(RENDERER_OVRTX), draws_appearance=APPEARANCE_NONE))
    with pytest.raises(ValueError, match="nothing to write an appearance into"):
        MoveCupPlayCfg(
            sensors=SensorsCfg(entries=(_shipped("scene"),), renderer=RENDERER_OVRTX),
            appearance=AppearanceCfg(sky=SkyCfg()),
        )


def test_the_same_appearance_beside_the_tracer_is_accepted() -> None:
    """The refusals above are about the pair, not about the statements: the default backend takes both."""
    cfg = MoveCupPlayCfg(
        sensors=SensorsCfg(entries=(replace(_shipped("wrist"), projection="fisheye_equidistant"),)),
        appearance=AppearanceCfg(sky=SkyCfg()),
    )
    assert cfg.sensors.renderer_backend().takes_rays is True
    assert cfg.sensors.views_without_appearance() == (), "every camera of this run reads the tracer's own appearance"


def test_an_unknown_renderer_is_refused_where_the_views_are() -> None:
    """A misspelt backend is a typo and not a backend, and it is refused while the task config is being built."""
    with pytest.raises(ValueError, match="unknown renderer 'newton_warpx'"):
        _play(renderer="newton_warpx")


def test_the_app_backed_backend_is_refused_with_the_route_that_would_make_it_real() -> None:
    """``isaac_rtx`` is Isaac Sim's, and a task that spells it is refused here unless the process is inside that app.

    A task config is where a run says which backend it wants, so the refusal belongs here — before a scene exists and
    before anything reaches the stack. What it says is the difference between a typo and a machine that has not
    installed a runtime: the name is known, the ``isaac_sim`` path is the one that supplies it, and the route to it is
    a standalone release the environment points at rather than a wheel (``docs/01-dependencies`` §11,
    ``docs/04-hardware`` §10). A lens **that reaches this camera** is refused first and for its own reason, because
    that is a statement the backend cannot take whether or not the app is installed — and the case below states it
    where it lands: the shipped ``wrist`` entry states its own lens, so a run-wide one beside it is the entry's field
    that is drawn and the refusal is about a camera that is actually handed a lens it cannot take.
    """
    if app_running():
        # Inside the app the backend builds, so the refusal this test is about is the one for a missing app; the
        # remainder of the file covers what the config looks like when there is one.
        return
    with pytest.raises(ImportError, match="ISAACSIM_PATH"):
        _play(renderer=RENDERER_ISAAC_SIM)
    with pytest.raises(ValueError, match="would never be drawn"):
        _play(
            entries=(replace(_shipped("wrist"), projection=None, fov_deg=None),),
            renderer=RENDERER_ISAAC_SIM,
            projection=MODE_PERSPECTIVE,
            fov_deg=75.0,
        )


def test_the_shipped_ovrtx_sheet_names_the_backend_and_the_sensors_it_claims_to_restate() -> None:
    """``examples/configs/ovrtx.yml`` is the one sheet that selects this backend, and it restates the shipped cameras.

    The tier documents ``renderer: ovrtx`` in several places and shipped no sheet that names it, so a measurement *of a
    run* through this backend had no file for a reader to repeat it from. The sheet cannot inherit the entries — a
    config file names no base and inherits from no preset (``docs/02-tasks`` §6) — so what is checked here is that the
    entries it does state are the shipped ones, that it selects this backend, and that it carries the two measured
    views. A machine that never installed the path skips this, as that machine's choice rather than as a failure.
    """
    pytest.importorskip("isaaclab_ov")
    sheet = load_task_config(REPO_ROOT / "examples" / "configs" / "ovrtx.yml")
    shipped = load_task_config(SHEET)
    assert sheet.sensors.renderer == RENDERER_OVRTX
    assert sheet.sensors.views == ("wrist", "scene")
    assert sheet.sensors.entries == shipped.sensors.entries, (
        "the sheet's header says it restates move-cup.yml's entries, so a drift here is a drift between two datasets"
    )
