"""The cube-in-plate task's spec, config and registry, plus the device-side twin of its success predicate.

The kernel parity block follows upstream's own guidance for migrated warp terms: the kernel's verdict equals an
independent pure-python computation of the same predicate, for a set of placements that each fail a different condition.
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from tasks.cube_plate.assets import (
    CUBE_BASE_XY,
    PLATE_OFFSET_Y,
    PLATE_RADIUS,
    plate_spawn_z,
    plate_usable_radius,
)
from tasks.cube_plate.cfg import GRIPPER_CLOSED_Q, CubePlateCfg, CubePlatePlayCfg
from tasks.cube_plate.task import CubePlateTask

IDENTITY = (0.0, 0.0, 0.0, 1.0)
"""``(x, y, z, w)`` for no rotation."""

REPO_ROOT = Path(__file__).resolve().parents[2]
SHEET = REPO_ROOT / "examples" / "configs" / "move-cup.yml"
"""The shipped sheet, which is where the scene kit's sensors are stated (`docs/02-tasks` §13).

Both manipulation families build the same robot, table and light, so the two measured camera mounts and the two contact
sensors this family's privileged group reads are stated once, there. This family has no sheet of its own because it has
no sensor of its own.
"""


def _sensors(*, cameras: tuple[str, ...] = ("wrist", "scene"), observe: tuple[str, ...] = ()):
    """Returns the shipped sensor block, narrowed to *cameras* and with the named ones stated as observations.

    A role is the entry's own field and the shipped sheet states none, so observing a camera is a statement this helper
    makes rather than one the sheet carries; the contact sensors are kept whatever the camera half asks for, because
    this task's ``privileged`` group reads the jaw forces and a sensor a sheet does not declare does not exist.
    """
    from tasks.cfg import SensorsCfg
    from tasks.config_file import load_task_config

    entries = []
    for entry in load_task_config(SHEET).sensors.entries:
        if entry.kind == "camera" and entry.name not in cameras:
            continue
        entries.append(replace(entry, role="observe") if entry.name in observe else entry)
    return SensorsCfg(entries=tuple(entries))


def test_the_declared_surface_is_the_cup_familys_dimension_for_dimension():
    """The observation surface is the study's independent variable, so the two tasks declare the same one.

    And the split is a claim about the *robot*: the group named ``policy`` holds what a controller on the robot has -
    its own joints and the command it was given - while where the object and the goal are sits in ``privileged`` beside
    the velocities and the contact forces. A camera-conditioned policy is therefore asked to read the object out of its
    frames rather than being handed it, which is the question this study is asking.
    """
    task = CubePlateTask(CubePlateCfg())
    groups = {group.name: group for group in task.spec.observations.groups}
    assert groups["policy"].dim == 17, "seven joints, seven velocities, two finger joints and the side command"
    assert groups["privileged"].dim == 16, "the cube's pose and velocity, the plate's centre, and what the jaws do"
    assert groups["policy"].terms == (
        "joint_pos_rel",
        "joint_vel_rel",
        "gripper_joint_pos",
        "side_command",
    )
    assert groups["privileged"].terms == (
        "cube_pos_in_base",
        "cube_quat_in_base",
        "cube_lin_vel",
        "goal_pos_in_base",
        "gripper_open_ratio",
        "gripper_contact_forces",
    )
    assert task.spec.action.dim == 8
    assert task.spec.action.closed_value == -1.0 and task.spec.action.open_value == 1.0
    assert task.spec.task_id == "OSL-CubePlate-Franka-Warp-v0"


def test_a_one_channel_term_is_named_by_the_term_and_a_wider_one_by_an_index():
    """The one naming rule a recording and a run have to agree on, because they read it from opposite ends.

    ``runtime.record.blocks_for_groups`` names a dataset's observation columns and ``policy.adapter.ModelController``
    looks a model's own channels back up in a group's row; a rule one of them applied and the other did not is a
    channel a model silently never gets. The scalar case is the one that caught it: a one-channel term is the term
    (``policy.side_command``), not ``policy.side_command.0``, which is a channel no recording ever wrote.
    """
    from tasks.spec import observation_channel_names

    assert observation_channel_names("policy", "side_command", 1) == ("policy.side_command",)
    assert observation_channel_names("policy", "joint_pos_rel", 3) == (
        "policy.joint_pos_rel.0",
        "policy.joint_pos_rel.1",
        "policy.joint_pos_rel.2",
    )
    assert observation_channel_names("privileged", "contact", 2)[-1] == "privileged.contact.1"
    with pytest.raises(ValueError, match="0 channel"):
        observation_channel_names("policy", "nothing", 0)


def test_an_observed_camera_is_a_group_of_pictures_in_the_spec_too():
    """A camera-conditioned task declares the pixel group, and its width is the frames' own.

    Observation is the entry's own role, so this is one field on one sensor entry rather than a second list beside the
    names: the wrist entry states ``observe`` and the group follows from the frames that entry renders.
    """
    cfg = CubePlateCfg(sensors=_sensors(observe=("wrist",)))
    task = CubePlateTask(cfg)
    camera = task.spec.observations.camera()
    assert camera is not None
    assert camera.kind == "rgb"
    assert camera.requires == ("camera.rgb",)
    assert camera.terms == ("wrist",)
    height, width = camera.image_shape
    assert camera.dim == height * width * 3


def test_the_success_spec_is_the_place_absolute_kind():
    """The kind the spec vocabulary reserved for a placement in a region, with the plate's numbers in it."""
    task = CubePlateTask(CubePlateCfg())
    success = task.spec.success
    assert success.kind == "place_absolute"
    assert success.goal_region == pytest.approx((plate_usable_radius(),))
    assert success.height_margin == pytest.approx(0.004)
    assert success.require_release is True
    assert success.side == "random", "the plate's side is drawn per episode, and the spec says so"
    assert json.loads(task.spec.manifest_json())["success"]["kind"] == "place_absolute"
    assert "Task/threshold_inside_radius" in task.metrics()


def test_the_metadata_carries_what_a_dataset_and_a_controller_need():
    """Identity is not enough: a checkpoint has to be able to say what the goal geometry was."""
    cfg = CubePlateCfg(sensors=_sensors())
    meta = CubePlateTask(cfg).spec.metadata
    assert meta["objects"] == ["cube", "plate"]
    assert meta["plate_radius"] == pytest.approx(PLATE_RADIUS)
    assert meta["plate_radius"] == pytest.approx(0.0594)
    assert meta["plate_thickness"] == pytest.approx(0.008)
    assert meta["plate_usable_radius"] == pytest.approx(plate_usable_radius())
    assert meta["place_z_offset"] == pytest.approx(0.034)
    assert meta["goal_gap"] == pytest.approx(0.0)
    assert meta["camera_views"] == ["wrist", "scene"]
    assert set(meta["camera_mounts"]["wrist"]) == {
        "renderer",
        "bind",
        "frame",
        "projection",
        "fov_deg",
        "width",
        "height",
        "radial",
        "tangential",
        "polynomial",
        "angular_limit_deg",
        "clipping_range",
        "eye",
        "lookat",
        "up",
    }, (
        "every statement about one camera is in the manifest — the backend that draws it, what carries it, its lens and "
        "near plane, and where it stands"
    )


def test_the_camera_views_and_the_placement_side_are_part_of_the_hash():
    """Two runs whose cameras or whose side command differ are two different tasks, by hash.

    A run's cameras are the entries it carries, so a wrist-only collection is one entry fewer rather than one name
    fewer — and the spec has to tell the two apart, because what was collected is the study's variable.
    """
    base = CubePlateTask(CubePlateCfg(sensors=_sensors())).spec.spec_hash()
    wrist_only = CubePlateTask(CubePlateCfg(sensors=_sensors(cameras=("wrist",)))).spec
    assert wrist_only.metadata["camera_views"] == ["wrist"]
    assert wrist_only.spec_hash() != base
    fixed_side = CubePlateCfg(sensors=_sensors())
    fixed_side.placement_side = "right"
    assert CubePlateTask(fixed_side).spec.spec_hash() != base


def test_the_config_derives_the_cubes_grasp_geometry():
    """The grasp is the kit's cube grasp, resolved here rather than restated."""
    cfg = CubePlateCfg()
    assert cfg.grasp_z_offset == pytest.approx(0.05373)
    assert cfg.side_grasp_height == pytest.approx(0.007)
    assert cfg.gripper_closed_q == pytest.approx(0.028)
    assert cfg.gripper_closed_q == pytest.approx(GRIPPER_CLOSED_Q)
    assert cfg.grasp_press == pytest.approx(0.002)
    assert cfg.place_z_offset == pytest.approx(0.034)
    assert cfg.goal_gap == pytest.approx(0.0)
    assert cfg.episode.length_s == pytest.approx(22.0)
    assert cfg.episode_length_s == pytest.approx(22.0)
    assert cfg.grasp_ready_joint_pos, "the starting pose decides which IK branch exists"
    assert cfg.actions.gripper_action.closed_expr, "the channel's closed endpoint is the grip"
    assert cfg.terminations.success.params["inside_radius"] == pytest.approx(plate_usable_radius())
    assert cfg.terminations.success.params["height_margin"] == pytest.approx(0.004)


def test_the_scene_defaults_put_the_cube_at_the_centre_and_the_plate_on_the_left():
    """The deterministic layout a config carries before any reset has drawn a side."""
    scene = CubePlateCfg().scene
    cube = scene.cube.init_state.pos
    plate = scene.plate.init_state.pos
    assert cube[0] == pytest.approx(CUBE_BASE_XY[0]) and cube[1] == pytest.approx(CUBE_BASE_XY[1])
    assert cube[2] == pytest.approx(0.03)
    assert plate[0] == pytest.approx(CUBE_BASE_XY[0])
    assert plate[1] == pytest.approx(PLATE_OFFSET_Y)
    assert plate[2] == pytest.approx(plate_spawn_z())
    assert scene.objects().keys() == {"cube", "plate"}


def test_a_bad_side_is_refused_when_the_config_is_built():
    """A setting that would never land is an error, and it is raised where it was set."""
    with pytest.raises(ValueError, match="placement_side must be"):
        CubePlateCfg(placement_side="sideways")


def test_the_play_variant_is_the_same_task_with_the_draw_removed():
    """Deterministic evaluation: no reset noise, one side, the same horizon and the same surface."""
    play = CubePlatePlayCfg()
    assert play.meta.task_id == "OSL-CubePlate-Franka-Warp-Play-v0"
    assert play.cube_reset_xy_noise == 0.0 and play.plate_reset_xy_noise == 0.0
    assert play.placement_side == "left"
    assert play.episode.length_s == pytest.approx(CubePlateCfg().episode.length_s)
    assert CubePlateTask(play).spec.observations.group("policy").dim == 17
    assert CubePlateTask(play).spec.spec_hash() != CubePlateTask(CubePlateCfg()).spec.spec_hash()


def test_the_family_is_registered_and_a_runner_can_name_it_without_importing_it():
    """The Module 02 §T7 requirement: enumerable on a machine with no GPU, loadable when there is one."""
    from tasks import registry

    assert "OSL-CubePlate-Franka-Warp-v0" in registry.task_ids()
    assert "OSL-CubePlate-Franka-Warp-Play-v0" in registry.task_ids()
    assert registry.family_of("OSL-CubePlate-Franka-Warp-v0") == "cube_plate"
    assert registry.registration("OSL-CubePlate-Franka-Warp-v0").cfg_entry == "tasks.cube_plate.cfg:CubePlateCfg"
    assert registry.load_cfg("OSL-CubePlate-Franka-Warp-v0").__name__ == "CubePlateCfg"
    assert registry.load_env("OSL-CubePlate-Franka-Warp-v0").__name__ == "CubePlateEnv"
    assert registry.load_cfg("OSL-CubePlate-Franka-Warp-Play-v0").__name__ == "CubePlatePlayCfg"


# ---------------------------------------------------------------------------- device parity

warp = pytest.importorskip("warp")
wp = warp  # noqa: N816 - the library's own name

from tasks.cube_plate.success import place_on_plate_success  # noqa: E402
from tasks.cube_plate.task import CubePlateTask as _Task  # noqa: E402
from tasks.mdp import terminations as term  # noqa: E402
from tasks.interfaces import TaskState  # noqa: E402

DEVICE = "cuda:0" if wp.get_cuda_devices() else "cpu"

PLATE = (0.50, -0.17, plate_spawn_z())
CLOSED_Q = 0.028
OPEN_Q = 0.04

SCENARIOS: dict[str, dict] = {
    "on the plate": {"offset": (0.0, 0.0)},
    "on the table": {"offset": (0.0, 0.0), "z": 0.0 + 0.030},
    "off the rim": {"offset": (plate_usable_radius() + 0.01, 0.0)},
    "tipped": {"offset": (0.0, 0.0), "quat": (0.7071068, 0.0, 0.0, 0.7071068)},
    "still held": {"offset": (0.0, 0.0), "gripper": CLOSED_Q},
    "moving": {"offset": (0.0, 0.0), "speed": 0.4},
}


def _scenario_arrays(case: dict) -> dict[str, object]:
    """Builds the three slot arrays and the finger state for one scenario."""
    offset_x, offset_y = case.get("offset", (0.0, 0.0))
    z = case.get("z", plate_spawn_z() + 0.5 * 0.008 + 0.030)
    quat = case.get("quat", IDENTITY)
    cube = np.array([[[PLATE[0] + offset_x, PLATE[1] + offset_y, z, *quat]]], dtype=np.float32)
    plate = np.array([[[PLATE[0], PLATE[1], PLATE[2], *IDENTITY]]], dtype=np.float32)
    cube_vel = np.zeros((1, 1, 6), dtype=np.float32)
    cube_vel[0, 0, 1] = case.get("speed", 0.0)
    zero_vel = np.zeros((1, 1, 6), dtype=np.float32)
    return {
        "poses": [
            wp.array(cube, dtype=wp.transformf, device=DEVICE),
            wp.array(plate, dtype=wp.transformf, device=DEVICE),
            wp.array(plate, dtype=wp.transformf, device=DEVICE),
        ],
        "vels": [
            wp.array(cube_vel, dtype=wp.spatial_vectorf, device=DEVICE),
            wp.array(zero_vel, dtype=wp.spatial_vectorf, device=DEVICE),
            wp.array(zero_vel, dtype=wp.spatial_vectorf, device=DEVICE),
        ],
        "joint_pos": wp.array(np.array([[case.get("gripper", OPEN_Q)] * 2], dtype=np.float32), dtype=wp.float32, device=DEVICE),
    }


def _run_kernel(case: dict, *, hold_steps: int = 1, steps: int = 1) -> bool:
    """Runs the device predicate for *steps* steps and returns whether success latched."""
    arrays = _scenario_arrays(case)
    hold = wp.zeros((1,), dtype=wp.int32, device=DEVICE)
    first = wp.full((1,), -1, dtype=wp.int32, device=DEVICE)
    count = wp.zeros((1,), dtype=wp.int32, device=DEVICE)
    out = wp.zeros((1,), dtype=wp.bool, device=DEVICE)
    inputs = [
        *arrays["poses"],
        *arrays["vels"],
        arrays["joint_pos"],
        wp.array(np.array([0, 1], dtype=np.int32), dtype=wp.int32, device=DEVICE),
        wp.array(np.array([0], dtype=np.int32), dtype=wp.int32, device=DEVICE),
        wp.array(np.array([1], dtype=np.int32), dtype=wp.int32, device=DEVICE),
        CLOSED_Q,
        OPEN_Q,
        plate_usable_radius(),
        0.5 * 0.008,
        0.030,
        0.004,
        0.95,
        0.90,
        0.05,
        hold_steps,
        hold,
        first,
        count,
        out,
    ]
    for _ in range(steps):
        wp.launch(kernel=term._place_on_plate_kernel, dim=1, inputs=inputs, device=DEVICE)
    wp.synchronize()
    return bool(out.numpy()[0])


@pytest.mark.parametrize("name", sorted(SCENARIOS))
def test_the_device_predicate_agrees_with_the_pure_one(name: str):
    """The kernel and the pure reference must judge every placement the same way."""
    case = SCENARIOS[name]
    offset_x, offset_y = case.get("offset", (0.0, 0.0))
    state = TaskState(
        target_pos=(PLATE[0] + offset_x, PLATE[1] + offset_y, case.get("z", 0.038)),
        target_quat=case.get("quat", IDENTITY),
        reference_pos=PLATE,
        gripper_open_ratio=(case.get("gripper", OPEN_Q) - CLOSED_Q) / (OPEN_Q - CLOSED_Q),
        target_lin_vel=(0.0, case.get("speed", 0.0), 0.0),
    )
    task = _Task(CubePlateCfg())
    expected = task.success_check(state).success
    assert _run_kernel(case) is expected


def test_the_device_latch_needs_its_hold_window():
    """One step of a true predicate does not latch; the window does."""
    assert _run_kernel(SCENARIOS["on the plate"], hold_steps=3, steps=2) is False
    assert _run_kernel(SCENARIOS["on the plate"], hold_steps=3, steps=3) is True


@pytest.mark.parametrize("cfg_type", [CubePlateCfg, CubePlatePlayCfg])
@pytest.mark.parametrize("approach", ["top", "side"])
def test_default_closing_axis_reaches_the_scripted_controller_resolved(cfg_type, approach):
    from control.scripted import CLOSING_AXIS_SOURCES

    cfg = cfg_type(grasp_approach=approach)
    assert cfg.grasp_closing_axis == "free"
    assert cfg.grasp_closing_axis in CLOSING_AXIS_SOURCES


@pytest.mark.parametrize("cfg_type", [CubePlateCfg, CubePlatePlayCfg])
@pytest.mark.parametrize("axis", ["free", "object"])
def test_explicit_closing_axis_is_preserved(cfg_type, axis):
    assert cfg_type(grasp_closing_axis=axis).grasp_closing_axis == axis
