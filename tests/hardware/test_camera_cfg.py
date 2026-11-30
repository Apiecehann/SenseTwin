"""The camera config a mount produces: the offset's convention, the prim's frame, and the sheet's own numbers.

`tests/hardware/test_camera_tier.py` pins what a mount *is* — where it sits, which way it looks, what a projection
through its lens puts where. This pins the step that turns a mount into the upstream camera: the rotation written into
``CameraCfg.offset``, the prim path the camera is spawned at, and the handful of fields that are the recording's
business rather than the mount's. Its mounts come from the sheet that states them
(``examples/configs/move-cup.yml``), because the tier carries no camera of its own.

**The convention is the whole of the offset check.** ``CameraCfg.OffsetCfg`` is interpreted according to its
``convention`` field and converted to OpenGL before the prim is authored, so a quaternion that is right in the world
convention is a 90-degree roll when labelled OpenGL — and an image of a rolled scene still looks like a scene. The
assertions here are therefore on the *rotation matrix*, rebuilt from the quaternion, against the axes the mount names:
the camera's ``-Z`` must be the mount's view direction and its ``+Y`` the mount's up.
"""

from __future__ import annotations

import math
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pytest

from hardware.robots.franka import FRANKA_EE_BODY
from hardware.sensors import rays
from hardware.sensors.camera import (
    CAMERA_CLIPPING_RANGE,
    CAMERA_DATA_TYPES,
    CAMERA_KIND,
    CAMERA_UPDATE_PERIOD,
    ROBOT_PRIM_NAME,
    CameraMount,
    camera_cfg,
    camera_entity_name,
    camera_mounts,
    camera_orientation,
    camera_prim_path,
)
from hardware.sensors.kinds import SensorCfg
from hardware.sensors.lens import PROJECTION_MODES, Distortion, LensModel
from tasks.cfg import CONTROL_HZ, SensorsCfg
from tasks.config_file import load_task_config
from tasks.kit import bind_entity, bind_sensors, scene_entity_names, scene_frames
from tasks.move_cup.assets import MoveCupSceneCfg

SHEET = Path(__file__).resolve().parents[2] / "examples" / "configs" / "move-cup.yml"
"""The sheet that states both shipped cameras: the one home of their mounts."""

_CFG = load_task_config(SHEET)
WRIST_ENTRY = _CFG.sensors.entry("wrist")
SCENE_ENTRY = _CFG.sensors.entry("scene")
SHIPPED = _CFG.sensors.resolved_mounts()
"""The two mounts the sheet states, in panel order."""
_BY_NAME = {mount.name: mount for mount in SHIPPED}
WRIST_CAMERA = _BY_NAME["wrist"]
SCENE_CAMERA = _BY_NAME["scene"]

WRIST_CLIPPING_RANGE: tuple[float, float] = (0.0574, 1000.0)
"""The near and far planes the sheet's ``wrist`` entry states [m] — the palm shell's far side, measured in 0.05 mm
steps on the RTX backend (``docs/04-hardware`` §13.1). The tier's default is :data:`CAMERA_CLIPPING_RANGE`."""

#: A camera the sheet does not state, as one whole entry — which is what such a camera has to be: it stands over the
#: table looking down at it, and every field of it is the run's because there is no measurement to inherit.
TABLE_TOP = SensorCfg(
    name="tabletop",
    kind="camera",
    bind="Table",
    eye=(0.5, 0.0, 1.2),
    lookat=(0.5, 0.0, 0.0),
    up=(1.0, 0.0, 0.0),
    projection="perspective",
    fov_deg=60.0,
    width=320,
    height=180,
)


def _fields(mount: CameraMount, **overrides: object) -> CameraMount:
    """Returns the mount with some fields replaced, for building a variant of it."""
    values = {name: getattr(mount, name) for name in CameraMount.__dataclass_fields__}
    values.update(overrides)
    return CameraMount(**values)  # type: ignore[arg-type]


def _matrix(quat: tuple[float, float, float, float]) -> np.ndarray:
    """Returns the rotation matrix of an ``(x, y, z, w)`` quaternion."""
    x, y, z, w = quat
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def _unit(values) -> np.ndarray:
    """Returns a unit vector."""
    vector = np.asarray(values, float)
    return vector / np.linalg.norm(vector)


@pytest.mark.parametrize("mount", SHIPPED, ids=[mount.name for mount in SHIPPED])
def test_the_offset_puts_the_mounts_view_direction_on_the_cameras_back_axis(mount: CameraMount) -> None:
    """A camera looks down its own ``-Z``, so the third column of the authored rotation must be ``-forward``."""
    rotation = _matrix(camera_orientation(mount))
    assert rotation[:, 2] == pytest.approx(-_unit(mount.forward), abs=1e-6)
    assert rotation[:, 0] == pytest.approx(_unit(np.cross(mount.forward, mount.up)), abs=1e-6)


@pytest.mark.parametrize("mount", SHIPPED, ids=[mount.name for mount in SHIPPED])
def test_the_offset_puts_the_mounts_up_on_the_cameras_up_axis(mount: CameraMount) -> None:
    """``+Y`` is up in the OpenGL convention, and the mount's up is what fixes the image's roll.

    The up *hint* is orthogonalised first, exactly as :meth:`CameraMount.pose` and the software renderer's projection
    do: the scene camera's world-up hint is 29.6 degrees off its view direction, so its own up axis is that hint with
    the component along the view removed. Asserting the raw hint would be asserting a rotation that is not one.
    """
    forward = _unit(mount.forward)
    hint = np.asarray(mount.up, float)
    expected = hint - float(np.dot(hint, forward)) * forward
    expected = expected / np.linalg.norm(expected)
    rotation = _matrix(camera_orientation(mount))
    assert rotation[:, 1] == pytest.approx(expected, abs=1e-6)


@pytest.mark.parametrize("mount", SHIPPED, ids=[mount.name for mount in SHIPPED])
def test_the_offset_is_a_proper_rotation(mount: CameraMount) -> None:
    """Orthonormal and right-handed: anything else is a mirrored or sheared camera."""
    rotation = _matrix(camera_orientation(mount))
    assert rotation @ rotation.T == pytest.approx(np.eye(3), abs=1e-6)
    assert float(np.linalg.det(rotation)) == pytest.approx(1.0, abs=1e-6)


def test_a_mount_whose_up_is_parallel_to_its_view_is_refused() -> None:
    """The roll is then undefined, and any perpendicular this function picked would be a hidden choice."""
    degenerate = _fields(WRIST_CAMERA, up=WRIST_CAMERA.forward)
    with pytest.raises(ValueError, match="up hint parallel"):
        camera_orientation(degenerate)


def test_the_wrist_camera_is_spawned_under_the_hand_body() -> None:
    """A camera beside the robot instead of under the hand is a world-fixed camera that starts where the hand was."""
    path = camera_prim_path(WRIST_CAMERA)
    assert path == "{ENV_REGEX_NS}/Robot/panda_hand/Camera_wrist"
    assert WRIST_CAMERA.bind == f"{ROBOT_PRIM_NAME}/{FRANKA_EE_BODY}"
    assert path.startswith(f"{{ENV_REGEX_NS}}/{WRIST_CAMERA.bind}/")


def test_the_scene_camera_is_spawned_under_the_environment() -> None:
    """Fixed in the world means fixed to the environment's own frame, not to a body."""
    assert camera_prim_path(SCENE_CAMERA) == "{ENV_REGEX_NS}/Camera_scene"
    assert SCENE_CAMERA.bind is None


def test_the_prim_path_follows_the_bind_the_mount_states() -> None:
    """The bind is stated relative to the environment, so a camera bolted elsewhere is the same prim under it."""
    path = camera_prim_path(replace(WRIST_CAMERA, bind="Table"))
    assert path == "{ENV_REGEX_NS}/Table/Camera_wrist"


@pytest.mark.parametrize("mount", SHIPPED, ids=[mount.name for mount in SHIPPED])
def test_a_camera_config_carries_the_mounts_transform_and_lens(mount: CameraMount) -> None:
    """Every number the mount owns has to arrive in the config, or the mount is not what is rendered."""
    cfg = camera_cfg(mount)
    assert cfg.prim_path == camera_prim_path(mount)
    assert cfg.offset.pos == pytest.approx(mount.position)
    assert cfg.offset.convention == "opengl"
    assert cfg.offset.rot == pytest.approx(camera_orientation(mount))
    assert (cfg.width, cfg.height) == (mount.width, mount.height)
    assert cfg.spawn.focal_length == pytest.approx(mount.focal_length)
    assert cfg.spawn.horizontal_aperture == pytest.approx(mount.horizontal_aperture)
    assert cfg.spawn.clipping_range == pytest.approx(mount.clipping_range)
    # The lens only ever enters the intrinsics as this ratio (see `CameraMount.focal_px`), so the config has to keep
    # the ratio the projection was derived with.
    assert cfg.width * cfg.spawn.focal_length / cfg.spawn.horizontal_aperture == pytest.approx(mount.focal_px)


def test_the_wrist_mount_starts_seeing_past_the_palm_it_is_bolted_inside() -> None:
    """The one mount whose lens sits inside a body's own surface, and the range that answers it.

    A backend that reads the camera prim draws the palm's inner wall otherwise — measured, this frame is **0.00/255**
    at the tier's default 5 mm near plane. The number itself is the palm shell's far side, measured in 0.1 mm steps on
    the RTX backend (``docs/04-hardware`` §10); what is pinned here is that the entry states it, that it is not the
    default, and that a camera in the open air is unaffected.
    """
    assert WRIST_ENTRY.clipping_range == WRIST_CLIPPING_RANGE, "the sheet's entry is where the range is stated"
    assert WRIST_CAMERA.clipping_range == WRIST_CLIPPING_RANGE
    assert WRIST_CLIPPING_RANGE[0] > CAMERA_CLIPPING_RANGE[0], "the palm's far side is further than the default"
    assert WRIST_CLIPPING_RANGE[1] == CAMERA_CLIPPING_RANGE[1], "the far plane is the tier's own"
    assert SCENE_ENTRY.clipping_range == (), "a camera in the open air states no range of its own"
    assert SCENE_CAMERA.clipping_range == CAMERA_CLIPPING_RANGE, "so it takes the tier's own"
    assert camera_cfg(WRIST_CAMERA).spawn.clipping_range == pytest.approx(WRIST_CLIPPING_RANGE)
    assert camera_cfg(SCENE_CAMERA).spawn.clipping_range == pytest.approx(CAMERA_CLIPPING_RANGE)
    # A re-lensed wrist camera is the same mount in the same place, so it keeps the range: the near plane is a fact
    # about the body it is bolted inside, not about the projection.
    relensed = _fields(WRIST_CAMERA, lens=LensModel.from_focal_px(200.0, width=480, height=270))
    assert camera_cfg(relensed).spawn.clipping_range == pytest.approx(WRIST_CLIPPING_RANGE)


@pytest.mark.parametrize("mode", PROJECTION_MODES)
def test_any_projection_can_be_asked_for_and_the_prim_keeps_the_nominal_pinhole(mode: str):
    """The renderer boundary is gone: the tracer takes rays, so the config no longer refuses a projection.

    ``camera_cfg`` still authors a ``PinholeCameraCfg`` from the mount's two numbers, because that is what the prim is
    and what the RTX backend reads — and the Warp tracer's own fallback, if nobody installs rays. The frame itself
    comes from :func:`~hardware.sensors.camera.install_lens`, which is why every mode builds here — a lens whose frame
    reaches past its own projection included, since the pixels it has no ray for are drawn black rather than refused
    (``tests/hardware/test_camera_tier_readers.py``).
    """
    focal_px = 200.0 if mode == "orthographic" else 320.0
    lens = LensModel.from_focal_px(focal_px, width=WRIST_CAMERA.width, height=WRIST_CAMERA.height, mode=mode)
    cfg = camera_cfg(_fields(WRIST_CAMERA, lens=lens))
    assert (cfg.width, cfg.height) == (WRIST_CAMERA.width, WRIST_CAMERA.height)
    assert cfg.spawn.focal_length == pytest.approx(lens.focal_length)
    assert cfg.spawn.horizontal_aperture == pytest.approx(lens.horizontal_aperture)


def test_a_frame_the_lens_has_no_ray_for_is_a_camera_like_any_other():
    """The case this used to refuse, and why it is built now.

    A fisheye's image circle can be smaller than the sensor: the pixels outside it are not directions, and the grid
    repeats the projection's edge across them. That is a *frame* with a black region rather than a camera that cannot
    exist — the mask is applied where the frame is read (``hardware.sensors.camera``) — so the config is built, and
    ``rays.limitation`` is what says how much of the frame is black.
    """
    unreachable = _fields(
        WRIST_CAMERA, lens=LensModel.from_focal_px(60.0, width=480, height=270, mode="fisheye_orthographic")
    )
    cfg = camera_cfg(unreachable)
    assert cfg.spawn.focal_length == pytest.approx(unreachable.lens.focal_length)
    assert rays.limitation(unreachable.lens), "... and the sentence that says the frame is mostly black exists"
    # A distorted, off-centre fisheye has a ray for every pixel: the other side of the same boundary.
    drawn = LensModel.from_focal_px(
        152.8,
        width=480,
        height=270,
        mode="fisheye_equidistant",
        principal_point=(200.0, 120.0),
        distortion=Distortion(radial=(0.1, 0.0, 0.0)),
    )
    assert rays.limitation(drawn) == ""
    assert camera_cfg(_fields(WRIST_CAMERA, lens=drawn)).spawn.focal_length == pytest.approx(drawn.focal_length)


def test_a_camera_asks_for_rgbd_and_states_no_cadence_of_its_own() -> None:
    """The output kinds and the cadence are the recording's, and the cadence is the *reader's* rather than a clock's.

    The run hands every kind its own ``update_period`` — **1/30 s** here — and a camera does **not** take it: it is the
    cadence the run reads at, and a camera read at that interval is the case the schedule gets wrong. Upstream keeps the
    period with a **float32** clock and a 1e-6 epsilon (``update_timestamp_kernel``), and two absolute float32 timestamps
    one control step apart drift past that epsilon about four seconds into a run — measured: the window at control step
    **122** was **0.033330917 s** against the period's **0.033333335 s**, so a camera at 1/30 handed back the frame it
    already had on **60 of 240** reads (``tests/integration/test_camera_render.py`` holds the behaviour). The kind states
    its own answer instead, and an entry that states a period is honoured — the pad's rule exactly
    (:data:`hardware.sensors.tactile.PAD_UPDATE_PERIOD`).
    """
    cfg = camera_cfg(WRIST_CAMERA)
    assert cfg.data_types == ["rgb", "depth"]
    assert cfg.update_period == pytest.approx(CAMERA_UPDATE_PERIOD)
    assert CAMERA_UPDATE_PERIOD == 0.0, "no schedule at all, which is what makes every read the state it is taken in"
    built = CAMERA_KIND.build(WRIST_ENTRY, update_period=1.0 / CONTROL_HZ)
    assert built.update_period == pytest.approx(CAMERA_UPDATE_PERIOD), (
        "the run's 1/30 s is what the run reads at, not a period this kind keeps"
    )
    stated = CAMERA_KIND.build(replace(WRIST_ENTRY, update_period=0.5), update_period=1.0 / CONTROL_HZ)
    assert stated.update_period == pytest.approx(0.5), "a file that asks for a slower read is a statement too"


def test_the_cameras_data_types_are_the_rungs_own_rgb_and_depth() -> None:
    """Two constants say "rgb and depth" — the camera's and the run's ladder — and they must not drift apart.

    ``CAMERA_DATA_TYPES`` is what a mount asks the sensor for; ``deps.facts.VISION_TIERS["rgbd"]`` is what the run's
    tier means and what the capability set is built from. A camera asking for one kind while the tier that publishes
    `camera.<kind>` promises another would be a silent mismatch: the spec check would pass and the frame would be
    missing.
    """
    from deps.facts import VISION_TIERS

    assert CAMERA_DATA_TYPES == VISION_TIERS["rgbd"] == ("rgb", "depth")


def test_a_camera_tracks_its_parent() -> None:
    """Upstream reads the pose once at initialization unless this is set, which freezes a body-mounted camera."""
    assert camera_cfg(WRIST_CAMERA).update_latest_camera_pose is True


def test_the_renderer_is_the_one_this_framework_renders_with() -> None:
    """``CameraCfg.renderer_cfg`` has a default of its own — the RTX backend — so a camera must name its renderer."""
    from deps import NewtonWarpRendererCfg

    cfg = camera_cfg(WRIST_CAMERA)
    assert isinstance(cfg.renderer_cfg, NewtonWarpRendererCfg)
    assert cfg.renderer_cfg.renderer_type == "newton_warp"
    # The ray budget's own defaults, which docs/04-hardware §4 states: textures on (a converted model file's
    # texture is drawn because of this), shadows and nothing else off, and a kilometre of range.
    assert cfg.renderer_cfg.enable_textures is True
    assert cfg.renderer_cfg.enable_shadows is False
    assert cfg.renderer_cfg.enable_ambient_lighting is True
    assert cfg.renderer_cfg.enable_backface_culling is True
    assert cfg.renderer_cfg.max_distance == pytest.approx(1000.0)


def test_a_named_renderer_overrides_the_default() -> None:
    """A caller that wants different tracer settings says so, rather than editing the mount.

    Compared by value rather than by identity: a ``configclass`` copies the values it is given, so the same settings
    arrive as a different object.
    """
    from deps import NewtonWarpRendererCfg

    custom = NewtonWarpRendererCfg(enable_shadows=True, max_distance=12.5)
    cfg = camera_cfg(WRIST_CAMERA, renderer_cfg=custom)
    assert cfg.renderer_cfg == custom
    assert cfg.renderer_cfg.enable_shadows is True
    assert cfg.renderer_cfg.max_distance == pytest.approx(12.5)


def test_binding_entries_builds_exactly_those_cameras() -> None:
    """The entries are the whole of the choice: a sensor the block does not state is a camera never constructed.

    Including a camera the scene class does not declare: Isaac Lab builds one entity per attribute of the scene config,
    so a name the task defines is carried by *writing* it — and one a previous call wrote is cleared rather than left
    behind, which is the same rule in the other direction. **The class declares none of them**: this scene's own camera
    fields are the binder's writing, so a name is present exactly when an entry named it.
    """
    scene = MoveCupSceneCfg()
    assert not any(name.startswith("camera_") for name in vars(scene)), (
        "the scene class declares no sensor field: a camera exists once an entry is written, and a reader that wants to "
        "know whether a run has one asks its block"
    )
    bind_sensors(scene, SensorsCfg(entries=(WRIST_ENTRY,)), update_period=1.0 / CONTROL_HZ)
    assert scene.camera_wrist is not None
    assert getattr(scene, "camera_scene", None) is None, "a camera the block does not state is never written"
    bind_sensors(scene, SensorsCfg(entries=(SCENE_ENTRY, WRIST_ENTRY)), update_period=1.0 / CONTROL_HZ)
    assert scene.camera_wrist is not None and scene.camera_scene is not None
    bind_sensors(scene, SensorsCfg(), update_period=1.0 / CONTROL_HZ)
    assert scene.camera_wrist is None and scene.camera_scene is None

    # A camera of the task's own: a name no class declares, an entity written by this call.
    tabletop = camera_cfg(camera_mounts((TABLE_TOP,))[0])
    bind_sensors(scene, SensorsCfg(entries=(TABLE_TOP, WRIST_ENTRY)), update_period=1.0 / CONTROL_HZ)
    assert getattr(scene, "camera_tabletop") is not None, "a name the task defines is carried by writing it"
    assert scene.camera_tabletop.prim_path == tabletop.prim_path
    assert scene.camera_wrist is not None
    bind_sensors(scene, SensorsCfg(entries=(WRIST_ENTRY,)), update_period=1.0 / CONTROL_HZ)
    assert getattr(scene, "camera_tabletop") is None, "and a camera this run no longer carries is cleared"


def test_a_camera_the_sheet_does_not_state_is_one_whole_entry_of_its_own() -> None:
    """There is nothing to inherit: no measurement, no default, and no camera until the entry says what one is.

    ``tabletop`` is a camera the shipped sheet does not state, so it is a whole statement of the run's — and it
    resolves, binds and spawns like any other. What is refused is the *half* statement: every field of a camera's mount
    is the entry's to state, and one it leaves out is named. That holds of the lens as much as of the frame, which is
    why nothing downstream solves a lens again: by the time a mount exists it has one.
    """
    mount = camera_mounts((TABLE_TOP,))[0]
    assert mount.name == "tabletop"
    assert mount.position == (0.5, 0.0, 1.2)
    assert mount.bind == "Table"
    assert (mount.width, mount.height) == (320, 180)
    assert camera_prim_path(mount) == "{ENV_REGEX_NS}/Table/Camera_tabletop"

    scene = MoveCupSceneCfg()
    bind_sensors(scene, SensorsCfg(entries=(TABLE_TOP,)), update_period=1.0 / CONTROL_HZ)
    assert getattr(scene, "camera_tabletop") is not None

    with pytest.raises(ValueError, match="states no up"):
        camera_mounts((replace(WRIST_ENTRY, up=()),))
    with pytest.raises(ValueError, match="states no bind"):
        camera_mounts((replace(WRIST_ENTRY, bind=""),))
    with pytest.raises(ValueError, match="states no a resolution"):
        camera_mounts((replace(WRIST_ENTRY, height=None),))
    with pytest.raises(ValueError, match="states no projection"):
        camera_mounts((replace(WRIST_ENTRY, projection=None),))
    with pytest.raises(ValueError, match="states no fov_deg"):
        camera_mounts((replace(WRIST_ENTRY, fov_deg=None),))


def test_a_view_name_that_is_not_a_name_is_refused_where_it_becomes_one() -> None:
    """A name reaches a file's key, a scene entity and a prim path, so it has to be a name.

    Two layers refuse it and both are reachable: an *entry* states its own name, so :class:`SensorCfg` refuses one that
    is a path or holds a space before anything resolves it, and a name handed to the camera tier directly — the shape a
    command line's mapping has — is refused by :func:`camera_entity_name` where it first becomes a scene entity.
    """
    with pytest.raises(ValueError, match="is not a sensor name"):
        SensorCfg(name="head cam", kind="camera")
    with pytest.raises(ValueError, match="is not a sensor name"):
        SensorCfg(name="robot/hand", kind="camera")
    with pytest.raises(ValueError, match="is not a camera name"):
        camera_entity_name("robot/hand")
    with pytest.raises(ValueError, match="is not a camera name"):
        camera_mounts(({**asdict(TABLE_TOP), "name": "head cam"},))


def test_a_view_is_named_in_the_scene_as_the_entity_binding_builds() -> None:
    """A camera has two names — the entry a config declares and the entity a run reads frames from — and this is the map.

    It is worth pinning because reading the wrong camera's sensor is silent: every view returns a frame of the right
    shape and the only witness is the picture. The name is therefore asserted against the scene ``bind_sensors`` writes,
    which is what a run resolves through it.
    """
    scene = MoveCupSceneCfg()
    bind_sensors(scene, SensorsCfg(entries=(WRIST_ENTRY, SCENE_ENTRY)), update_period=1.0 / CONTROL_HZ)
    for entry in (WRIST_ENTRY, SCENE_ENTRY):
        name = camera_entity_name(entry.name)
        assert name == f"camera_{entry.name}"
        assert getattr(scene, name) is not None, f"{entry.name} is built as {name}, which the scene must carry"
    assert camera_entity_name("head") == "camera_head", "a name the sheet does not state is still a name"


def test_the_wrist_offset_is_still_behind_the_tool_point() -> None:
    """The config must not move the camera the mount's framing numbers were measured for."""
    rotation = _matrix(camera_orientation(WRIST_CAMERA))
    # Column 2 is the camera's back axis in the hand's frame; the mount sits along the hand's `+z`.
    assert rotation[:, 2] == pytest.approx([0.0, 0.0, -1.0], abs=1e-9)
    assert WRIST_CAMERA.position[2] < 0.0584
    assert math.isclose(camera_cfg(WRIST_CAMERA).offset.pos[2], WRIST_CAMERA.position[2])


def test_a_scene_states_the_frames_a_camera_may_be_bolted_to() -> None:
    """The frames of *this* scene, as the prim paths a bind is written with — and it is what a bind is checked against.

    Read off the scene config, because that is where a prim path is stated and the only thing that knows the answer
    before a stage exists. The cameras are not frames, so they are not offered; the dome light is not one either, because
    it is spawned once for the whole stage rather than once per environment, and a bind is a path within one environment.
    """
    scene = MoveCupSceneCfg()
    frames = scene_frames(scene)
    # The robot, the table and the three cups — and **not** the contact sensors, whose prim paths are body expressions
    # (`Robot/panda_.*finger`) rather than prims, nor the dome light, which is not inside an environment at all.
    assert set(frames) == {"Robot", "Table", "Cup_yellow", "Cup_green", "Cup_blue"}, f"got {frames}"
    assert frames.index("Robot") < frames.index("Table"), "in the scene's own field order"
    assert set(scene_entity_names(scene)) == set(frames), "one mapping, two readings"

    bind_sensors(scene, SensorsCfg(entries=(WRIST_ENTRY, SCENE_ENTRY)), update_period=1.0 / CONTROL_HZ)
    assert set(scene_frames(scene)) == set(frames), "the cameras a binding just wrote are not frames themselves"
    assert bind_entity(scene, "Robot/panda_hand") == ("robot", "panda_hand")
    assert bind_entity(scene, "Table") == ("table", None)
    with pytest.raises(ValueError, match="does not carry"):
        bind_entity(scene, "Tabel")
