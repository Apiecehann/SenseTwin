"""Which panels a recording draws, and what each frame says about itself.

The panel list, its lens and its resolution are the task sheet's until the caller names others, so ``view_names``,
``pad_names``, ``panel_lens`` and ``coefficients`` are held to the tier's own vocabulary; the banner, the captions and
the backend notice are held to the numbers they are read from.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from visualization.software import Camera


SHEET = Path(__file__).resolve().parents[2] / "examples" / "configs" / "move-cup.yml"
"""The sheet that states this project's two measured mounts: what each camera is bolted to, where it stands, and its lens.

There is no camera constant to import any more — the tier carries no camera of its own, because a mount is a fact about
the scene a task is written as rather than about the renderer (`docs/04-hardware` §13). So the tests below read the wrist
and the scene mount from the file the task ships, which is also what keeps every number in them the *measured* one
instead of a second copy of it.
"""

TACTILE_SHEET = Path(__file__).resolve().parents[2] / "examples" / "configs" / "tactile-pads.yml"
"""The sheet whose object is **not** the play variant's default: it states ``cup_spawn_mode: bar``.

The one sheet that can tell the two apart — every other sheet in `examples/configs` either states the default or states
nothing — which is why the object test below reads this one rather than the mount sheet.
"""

_SHIPPED: dict[Path, object] = {}
"""The built sheets, filled on first use and keyed by the file they were read from.

Lazily and once, because this module is importable without the simulator: building a sheet builds a task config, and
only the tests that need one ask for it.
"""


def _sheet(path: Path = SHEET):
    """Returns the built task config one shipped sheet describes, loading each file once for the whole module."""
    if path not in _SHIPPED:
        from tasks.config_file import load_task_config

        _SHIPPED[path] = load_task_config(path)
    return _SHIPPED[path]


def _mount(name: str):
    """Returns the shipped :class:`~hardware.sensors.camera.CameraMount` with this name, resolved from its own entry.

    Resolved through ``SensorsCfg.resolved_mounts`` rather than assembled here, so the mount a test holds is the mount
    the environment builds: an entry that says ``wrist`` and a mount that says something else cannot be two answers.
    """
    return next(mount for mount in _sheet().sensors.resolved_mounts() if mount.name == name)


def test_the_recorded_object_is_the_sheets_and_not_the_play_configs_default():
    """A sheet's object is part of what its numbers are about, so a recording of that sheet has to be of that object.

    ``tools/render_video.py`` read the sheet's ``sensors:`` block and nothing else, so a run of
    ``examples/render-video-tactile/run.sh`` — which passes the tactile sheet and names no mode — drew the *play*
    config's own default, the **60 mm benchmark cube**, while the sheet it is checked against states
    ``cup_spawn_mode: bar`` and carries a page of measurements of a bar's panels. That is the drawn-proxy-cup failure
    one layer up: the frames a person is asked to watch are of an object the sheet does not describe, and a number
    taken off them is a number about something else.
    """
    from tasks.move_cup.assets import CupSpawnMode
    from tasks.move_cup.cfg import MoveCupPlayCfg
    from tools.render_video import build_parser, video_overrides

    sheet = _sheet(TACTILE_SHEET)
    assert str(sheet.cup_spawn_mode) == CupSpawnMode.BAR.value, (
        f"{TACTILE_SHEET.name} has to state a mode the play config does not default to, and it states "
        f"{sheet.cup_spawn_mode!r}"
    )
    assert str(MoveCupPlayCfg().cup_spawn_mode) != CupSpawnMode.BAR.value, "and the two have to differ, or this is idle"

    named_none = build_parser().parse_args(["--task-config", str(TACTILE_SHEET)])
    overrides = video_overrides(named_none, sheet)
    assert overrides["cup_spawn_mode"] == sheet.cup_spawn_mode, "the sheet's object was left behind"
    assert overrides["sensors"] is sheet.sensors, "the sensors block is the sheet's, and it still is"
    assert MoveCupPlayCfg(**overrides).cup_spawn_mode == sheet.cup_spawn_mode, "and it is what the run is built with"

    named = build_parser().parse_args(["--cup-spawn-mode", "die"])
    assert video_overrides(named, sheet)["cup_spawn_mode"] == "die", "a caller who names one has named it"
    assert video_overrides(named, None)["cup_spawn_mode"] == "die", "and that holds with no sheet at all"
    assert video_overrides(build_parser().parse_args([]), None) == {"grasp_approach": "top"}, "no sheet, no object"


def test_the_frame_label_names_the_collision_pitch_and_not_only_the_sub_step_count():
    """A recording has to say what it was a recording *of*, and the sub-step count alone does not say it.

    Two of this project's own arms share a solver step of **208 us** and differ by 5x in the pitch their contacts are
    rebuilt at: 600 Hz with 8 sub-steps, and 120 Hz with 40. A label carrying the sub-step count alone draws those two
    frames identically, which is the same class of error as the video that showed an object the task does not ship —
    the artefact this file exists for, one layer down. And the physics rate is applied with the **control rate held**:
    the scripted controller's pacing is per *control* step, so a recording whose control rate moved is a recording of a
    different controller and not a finer version of this one.
    """
    from tasks.move_cup.cfg import MoveCupPlayCfg
    from tools.render_video import build_parser, hold_the_control_rate, solver_banner

    assert build_parser().parse_args([]).physics_dt is None, "the renderer is choosing a physics rate of its own"

    one_twenty = MoveCupPlayCfg()
    one_twenty.sim.physics.num_substeps = 40
    shipped_control = float(one_twenty.sim.dt) * int(one_twenty.decimation)
    hold_the_control_rate(one_twenty, 1.0 / 120.0)
    assert one_twenty.sim.dt == pytest.approx(1.0 / 120.0)
    assert one_twenty.decimation == 4, "a 120 Hz physics step needs four of them to hold a 30 Hz control step"
    assert float(one_twenty.sim.dt) * int(one_twenty.decimation) == pytest.approx(shipped_control), (
        "the control rate moved, so this is a recording of a different controller and not of a finer resolution"
    )

    six_hundred = MoveCupPlayCfg()
    six_hundred.sim.physics.num_substeps = 8
    banner_120, _ = solver_banner(one_twenty)
    banner_600, _ = solver_banner(six_hundred)

    # The two arms are *not* distinguishable by their solver step — that is the point of the pair.
    assert "208.3 us" in banner_120 and "208.3 us" in banner_600, "the two arms no longer share a solver step"
    assert "collision pitch   120 Hz" in banner_120
    assert "collision pitch   600 Hz" in banner_600
    assert banner_120 != banner_600, "two scenes five times apart in collision pitch drew the same label"
    assert "120 Hz physics x 4 ->  30.0 Hz control" in banner_120


def _about(axis: np.ndarray, degrees: float) -> np.ndarray:
    """Returns a rotation matrix of ``degrees`` about a unit ``axis`` (Rodrigues).

    Args:
        axis: ``(3,)`` unit rotation axis.
        degrees: Rotation angle [deg].

    Returns:
        The ``(3, 3)`` rotation matrix.
    """
    angle = math.radians(degrees)
    cross = np.array(
        [
            [0.0, -axis[2], axis[1]],
            [axis[2], 0.0, -axis[0]],
            [-axis[1], axis[0], 0.0],
        ]
    )
    return np.eye(3) + math.sin(angle) * cross + (1.0 - math.cos(angle)) * (cross @ cross)


def test_the_panels_keep_the_mounts_optics_at_whatever_size_the_panel_is():
    """A panel is the mount's field of view sampled at the video's size, not a stretched sensor image.

    ``focal_px`` is a length in pixels *on the mount's own sensor*; the same camera at a wider panel has a wider focal
    length in pixels and the same angle. Rendering the sensor and scaling the picture up would give the same framing
    with a quarter of the detail, and drawing it at the panel width with the sensor's focal length would crop it — so
    what is pinned is that a direction lands at the same fraction of the frame at every panel size, for **both** mounts
    the sheet states, which is the rule that has to hold whether a recording draws one view, the other, or both. The
    tool's own ``panel_lens`` is the code under test, which is what makes the rule the shipped one rather than a
    parallel implementation of it.
    """
    from tools.render_video import build_parser, panel_lens

    assert build_parser().parse_args([]).views is None, "the renderer is choosing views of its own again"
    assert build_parser().parse_args(["--views", "wrist"]).views == "wrist"
    assert build_parser().parse_args(["--views", "wrist,scene"]).views == "wrist,scene"

    for name in ("wrist", "scene"):
        mount = _mount(name)
        # 30 mm off the axis at 100 mm along it: the same world direction, projected at three panel sizes.
        point = np.array([[0.100, 0.030, 0.0]])
        fractions = set()
        for width, height in ((960, 540), (480, 270), (1280, 720)):
            lens = panel_lens(mount, width=width, height=height)
            camera = Camera(eye=(0.0, 0.0, 0.0), lookat=(1.0, 0.0, 0.0), width=width, height=height, lens=lens)
            pixels, depth, inside = camera.project(point)
            assert depth[0] > 0.0 and inside.all()
            assert lens.focal_px == pytest.approx(mount.focal_px * width / mount.width)
            fractions.add(round(float(pixels[0][0]) / width, 12))
            # The field of view, which is the thing that must not move with the panel size.
            assert lens.horizontal_fov_deg == pytest.approx(mount.horizontal_fov_deg, abs=1e-9)
        assert len(fractions) == 1, f"{mount.name}: the framing moved with the panel size: {sorted(fractions)}"
        expected = round(0.5 - mount.focal_px * 0.3 / mount.width, 12)
        assert fractions == {expected}, f"{mount.name}: the direction is not where the mount's optics put it"


def test_the_projection_flags_build_the_lens_the_tier_names():
    """``--projection``, ``--fov`` and the three distortion flags are the tier's own vocabulary, not a second one.

    The state renderer projects through whatever ``LensModel`` it is given, so every mode is drawable here and none of
    them is drawable by the ray tracer behind a run. The tool therefore has to build the *same* lens object the tier
    describes — a mode by its published name, a field of view solved for its focal length, coefficients in the order a
    calibration reports them — and the refusals have to come from there too: a Kannala-Brandt polynomial on a pinhole
    and a distortion on a panorama are not command-line errors, they are not lenses.
    """
    from tools.render_video import coefficients, panel_lens

    wrist = _mount("wrist")
    assert coefficients(None, "distortion", 3) == ()
    assert coefficients("-0.28, 0.07", "distortion", 3) == (-0.28, 0.07)
    assert coefficients(" 0.1 , 0.2 , 0.3 ", "distortion", 3) == (0.1, 0.2, 0.3)
    with pytest.raises(ValueError, match="at most 3"):
        coefficients("1,2,3,4", "distortion", 3)
    with pytest.raises(ValueError, match="separated by commas"):
        coefficients("barrel", "distortion", 3)

    shipped = panel_lens(wrist, width=480, height=270)
    assert shipped == wrist.lens, "no flags is the mount's own optics, exactly"

    fisheye = panel_lens(wrist, width=640, height=360, projection="fisheye_equidistant")
    assert fisheye.mode == "fisheye_equidistant" and fisheye.width == 640
    assert fisheye.focal_px == pytest.approx(wrist.focal_px * 640 / 480), "the flags re-framed more than the mode"

    reframed = panel_lens(wrist, width=480, height=270, fov=120.0)
    assert reframed.mode == "perspective", "a field of view on its own keeps the mount's own projection"
    assert reframed.horizontal_fov_deg == pytest.approx(120.0, abs=1e-6)

    bent = panel_lens(wrist, width=480, height=270, distortion="-0.28,0.07", tangential="0.001,-0.002")
    assert not bent.is_ideal and bent.distortion.radial == (-0.28, 0.07, 0.0)
    assert bent.distortion.tangential == (0.001, -0.002)
    assert bent.mode == "perspective"

    angular = panel_lens(wrist, width=480, height=270, projection="fisheye_equidistant", polynomial="0.02,-0.004")
    assert angular.distortion.polynomial == (0.02, -0.004)
    with pytest.raises(ValueError, match="Kannala-Brandt"):
        panel_lens(wrist, width=480, height=270, polynomial="0.02")
    with pytest.raises(ValueError, match="image plane"):
        panel_lens(wrist, width=480, height=270, projection="panoramic", distortion="0.1")
    with pytest.raises(ValueError, match="pinhole cannot have"):
        panel_lens(wrist, width=480, height=270, fov=200.0)
    with pytest.raises(ValueError, match="not one of"):
        panel_lens(wrist, width=480, height=270, projection="catadioptric")

    # The orthographic mode's own unit, and the two units cannot both be stated.
    flat = panel_lens(wrist, width=480, height=270, projection="orthographic", scale=48.0)
    assert flat.mode == "orthographic" and flat.focal_px == pytest.approx(48.0)
    assert flat.orthographic_extent_m == pytest.approx((10.0, 5.625))
    with pytest.raises(ValueError, match="two units"):
        panel_lens(wrist, width=480, height=270, projection="orthographic", fov=60.0, scale=48.0)
    with pytest.raises(ValueError, match="orthographic mode's own unit"):
        panel_lens(wrist, width=480, height=270, scale=48.0)


def test_the_views_are_the_task_configs_unless_the_tool_names_others():
    """The panel list is the *task's* until a caller says otherwise, which is what makes the config the record.

    A wrist-only collection, a scene-only one and one with both are the same task, and the difference has to be
    something the task config states and a recording reproduces - otherwise the manifest says the run carried two
    cameras while the frames show one. ``--views`` overrides deliberately, and it takes a *list* rather than a second
    boolean: two booleans cannot express the order of the panels, and the order is what the shipped layout is. The
    default is read off the shipped sheet, so "the config's own views" below is the panel order a run is handed rather
    than a second spelling of it.
    """
    from tools.render_video import view_names

    shipped = _sheet().sensors.views
    assert shipped == ("wrist", "scene"), "the shipped sheet's own panel order"
    assert view_names(None, shipped) == shipped, "the config's own views were not used"
    assert view_names("wrist", shipped) == ("wrist",)
    assert view_names("scene", shipped) == ("scene",)
    assert view_names("scene,wrist", shipped) == ("scene", "wrist"), "the caller's panel order was not kept"
    assert view_names("wrist scene", shipped) == ("wrist", "scene"), "a space-separated list is the same list"
    assert view_names("", shipped) == (), "the empty list is parsed as empty, and refused later with a reason"


def test_the_pads_are_the_task_configs_unless_the_tool_names_others():
    """The camera rule one field over: a recording cannot disagree with the sheet about which pads it carries.

    A pad panel is the *sensor's* own read rather than this rasteriser's opinion of the scene, so a tool that chose its
    own pads would be reading sensors the sheet never declared - the same failure as drawing a camera nobody stated.
    """
    from tools.render_video import pad_names

    shipped = ("pad_left", "pad_right")
    assert pad_names(None, shipped) == shipped
    assert pad_names("pad_left", shipped) == ("pad_left",)
    assert pad_names("pad_right,pad_left", shipped) == ("pad_right", "pad_left"), "the caller's panel order"
    assert pad_names("", shipped) == (), "the empty list is parsed as empty, and refused later with a reason"


def test_every_panel_is_captioned_from_the_mount_it_was_drawn_through():
    """A still has to say which camera drew it, and the line is derived rather than typed.

    The old caption said the wrist camera was "50 mm behind the tool point" and the scene view was "1.62 m from the
    table", both as literals - a second copy of two numbers the mounts already carry, which is how a caption ends up
    describing a camera that moved. These are read off the mount the sheet states, so the wrist line carries its own
    hand-frame position and the scene line its world position, and each names its own field of view.
    """
    from tools.render_video import view_caption

    wrist = _mount("wrist")
    caption = view_caption(wrist)
    assert caption.startswith("wrist view")
    assert wrist.bind in caption and "rigid on" in caption
    assert f"{wrist.position[2]:.3f}" in caption, "the mount's own height is not in its caption"
    assert "73.74 deg" in caption, "the mount's own field of view is not in its caption"

    scene = _mount("scene")
    caption = view_caption(scene)
    assert caption.startswith("scene view")
    assert "fixed in the world" in caption and "1.62, -1.34, 1.02" in caption
    assert "58.11 deg" in caption

    for mount in (wrist, scene):
        assert view_caption(mount).count("\n") == 0, "a caption that wraps would push the instrument block down"


def test_a_named_resolution_goes_through_the_instance_the_task_is_checked_against():
    """``--physics-preset`` has to record the arm the framework *runs*, and the task gets to refuse it.

    The two presets differ in exactly one thing — how often the collision pipeline rebuilds its contact manifold — so a
    recording that set the physics rate itself could label a scene "approximate" while running precise, or run an arm
    the task's own requirement refuses. It is the same single writer ``tools/run_task.py`` uses, and the check is the
    task's ``physics_requirement`` rather than a comparison written here.
    """
    from runtime.cfg import PHYSICS_PRESETS, InstanceCfg
    from tasks.move_cup.cfg import MoveCupPlayCfg
    from tools.render_video import build_parser, solver_banner

    args = build_parser().parse_args([])
    assert args.physics_preset is None, "the renderer is choosing a resolution of its own again"
    assert set(PHYSICS_PRESETS) == {"precise", "approximate"}

    banners = {}
    for name in sorted(PHYSICS_PRESETS):
        cfg = MoveCupPlayCfg()
        instance = InstanceCfg(physics_preset=name, num_envs=1)
        instance.apply(cfg)
        assert instance.violations({cfg.meta.task_id: cfg.physics_requirement}) == (), (
            f"the task refuses the {name!r} preset, so `--physics-preset {name}` cannot record it"
        )
        banners[name] = solver_banner(cfg)[0]

    assert "collision pitch   600 Hz" in banners["precise"]
    assert "collision pitch   300 Hz" in banners["approximate"]
    assert banners["precise"] != banners["approximate"], "two arms 2x apart in pitch drew the same label"
    # What the pair does *not* move, which is what makes the label a statement about one knob.
    assert "166.7 us" in banners["precise"] and "166.7 us" in banners["approximate"]
    assert " 30.0 Hz control" in banners["precise"] and " 30.0 Hz control" in banners["approximate"]


def test_the_free_axis_and_the_blocked_axis_are_read_from_the_same_rotation():
    """The line a viewer judges and the line the probe measures have to be the same decomposition.

    The two defects on this task are a rotation *about* the jaws' closing axis and a rotation *across* it. The first
    cannot be seen by the jaws at all — the distance they span along that axis is unchanged, so it is resisted by
    friction over the pad's face and by nothing else — and only the second widens the grasp. A viewer reported the
    free-axis creep twice while the instrument was quoting a scalar that mixed it with the wedge, so the recording now
    carries the split itself, computed from the hand frame the pads live in.

    A rotation purely about the closing axis must land entirely in ``free``, one purely across it entirely in
    ``blocked``, and the two components must be orthogonal — which is what makes the split a decomposition rather
    than two numbers that happen to add up.
    """
    from tools.render_video import decompose_in_hand
    axis = np.array([1.0, 0.0, 0.0])
    identity = np.eye(3)

    total, free, blocked = decompose_in_hand(identity, _about(axis, 30.0), identity, identity, axis)
    assert (total, free, blocked) == pytest.approx((30.0, 30.0, 0.0), abs=1e-6), (
        "a rotation about the closing axis is the free axis and nothing else"
    )

    total, free, blocked = decompose_in_hand(identity, _about(np.array([0.0, 1.0, 0.0]), 30.0), identity, identity, axis)
    assert free == pytest.approx(0.0, abs=1e-6), "a rotation across the axis was charged to the free axis"
    assert blocked == pytest.approx(30.0, abs=1e-6), "a rotation across the axis did not read as the wedge"
    assert total == pytest.approx(30.0, abs=1e-6)

    # The sign is kept on the free axis: a creep one way and the same creep the other are the same defect, but a
    # viewer watching a recording sees a direction, and a magnitude alone cannot be checked against that.
    assert decompose_in_hand(identity, _about(axis, -30.0), identity, identity, axis)[1] == pytest.approx(-30.0, abs=1e-6)

    # A rotation split between the two lands in both, and the Pythagorean sum is the whole rotation — the property
    # that makes "the free axis" and "the blocked axis" a frame rather than a labelling of two arbitrary numbers.
    mixed = _about(axis, 20.0) @ _about(np.array([0.0, 1.0, 0.0]), 20.0)
    total, free, blocked = decompose_in_hand(identity, mixed, identity, identity, axis)
    assert free != pytest.approx(0.0, abs=1e-3) and blocked != pytest.approx(0.0, abs=1e-3)
    assert math.sqrt(free**2 + blocked**2) == pytest.approx(total, abs=1e-6)

    # And the reference is the instant of the grip, not the world: rotating *both* frames together is the hand moving
    # with the object, which is not the object moving in the hand.
    hand = _about(np.array([0.0, 0.0, 1.0]), 40.0)
    total, free, blocked = decompose_in_hand(hand, hand @ _about(axis, 30.0), identity, identity, axis)
    assert (total, free, blocked) == pytest.approx((30.0, 30.0, 0.0), abs=1e-6), (
        "the hand's own motion was charged to the object"
    )


def test_the_backend_a_sheet_names_is_stated_rather_than_silently_not_drawn():
    """A sheet's ``renderer`` is a backend this tool cannot honour, and the frames drawn without it cannot say so.

    The two pictures are of the same scene and the wrong one is the plausible one: a software render of the collision
    meshes is a shaded, moving, full-colour picture of a cup on a table. One was believed — a **300**-frame video whose
    only other evidence was **1031** distinct colours, against the bar the RTX tests use, which is
    ``MIN_DISTINCT_COLOURS = 8`` and separates *a picture* from *a fill*
    (``tests/integration/test_renderer_backends.py``). A number that low cannot tell a backend from another. So the tool
    names the backend it is not, and points at the route that does draw through it.
    """
    from dataclasses import replace

    from hardware.sensors.renderers import RENDERER_NEWTON_WARP, RENDERER_OVRTX
    from tasks.cfg import SensorsCfg
    from tools.render_video import renderer_notice

    shipped = _sheet().sensors
    assert shipped.renderer in renderer_notice(shipped), "the notice names the backend the sheet itself states"

    # The backend the sheet would have to name to be drawn by it, built the way `tests/tasks/test_renderer_config.py`
    # builds one: the shipped entries, and the name of the other backend.
    notice = renderer_notice(SensorsCfg(entries=shipped.entries, renderer=RENDERER_OVRTX))
    assert RENDERER_OVRTX in notice, notice
    assert "visualization.software" in notice, "the notice has to say what draws instead"
    assert "video_from_recording" in notice, "the notice has to name the route that draws the backend's own frames"

    # ... and every backend the *cameras* name, which is a per-entry statement: a notice that named only the block's
    # field would leave the second camera's backend unmentioned, which is this line's whole purpose one camera over.
    wrist, scene = shipped.camera_entries()
    mixed = SensorsCfg(entries=(replace(wrist, renderer=RENDERER_NEWTON_WARP), replace(scene, renderer=RENDERER_OVRTX)))
    mixed_notice = renderer_notice(mixed)
    assert RENDERER_NEWTON_WARP in mixed_notice and RENDERER_OVRTX in mixed_notice, mixed_notice
