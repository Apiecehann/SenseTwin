"""The cube-in-plate task's own quantities: the plate's geometry, the success predicate, and the layout sampler.

Pure-unit tests: no simulator, no environment. What they pin is the arithmetic that the task's success *is* — the
footprint radius, the height a placement has to land at, and the two numbers the kernel and the controller read from the
same source.
"""

from __future__ import annotations

import math

import pytest
import torch

from tasks.cube_plate.assets import (
    CUBE_BASE_XY,
    CUBE_HALF_HEIGHT,
    OBJECT_NAMES,
    PLATE_OFFSET_Y,
    PLATE_RADIUS,
    PLATE_THICKNESS,
    build_objects,
    cube_half_height,
    place_z_offset,
    plate_origin_to_top,
    plate_spawn_z,
    plate_top_height,
    plate_usable_radius,
)
from tasks.cube_plate.reset import sample_layout, sample_plate_side
from tasks.cube_plate.success import PlaceCheck, place_on_plate_success, plate_goal_position
from tasks.kit import CUBE_SIDE, TABLE_HEIGHT
from tasks.spec import SuccessSpec
from tasks.interfaces import TaskState

SPEC = SuccessSpec(
    kind="place_absolute",
    side="random",
    goal_region=(plate_usable_radius(),),
    height_margin=0.004,
    upright_threshold=0.95,
    gripper_open_ratio=0.90,
    max_object_speed=0.05,
)

IDENTITY = (0.0, 0.0, 0.0, 1.0)
"""``(x, y, z, w)`` for no rotation: the cube lying flat, its own +z up."""

PLATE_ORIGIN = (0.50, -0.17, plate_spawn_z())


def state_on_plate(*, offset: tuple[float, float] = (0.0, 0.0), **overrides) -> TaskState:
    """Returns a state with the cube resting on the plate, moved by *offset* in the plate's frame."""
    fields = {
        "target_pos": (
            PLATE_ORIGIN[0] + offset[0],
            PLATE_ORIGIN[1] + offset[1],
            plate_top_height() + CUBE_HALF_HEIGHT,
        ),
        "target_quat": IDENTITY,
        "reference_pos": PLATE_ORIGIN,
        "gripper_open_ratio": 1.0,
        "target_lin_vel": (0.0, 0.0, 0.0),
    }
    fields.update(overrides)
    return TaskState(**fields)


def test_the_plates_geometry_is_one_statement_in_four_functions():
    """The plate's numbers are derived from its size, and the derivations are what the task reads."""
    assert plate_origin_to_top() == pytest.approx(0.5 * PLATE_THICKNESS)
    assert plate_spawn_z() == pytest.approx(TABLE_HEIGHT + 0.5 * PLATE_THICKNESS)
    assert plate_top_height() == pytest.approx(TABLE_HEIGHT + PLATE_THICKNESS)
    assert cube_half_height() == pytest.approx(0.5 * CUBE_SIDE)
    # The goal: the plate's top surface, plus half a cube, above the plate's own (centred) origin.
    assert place_z_offset() == pytest.approx(plate_top_height() + CUBE_HALF_HEIGHT - plate_spawn_z())
    assert place_z_offset() == pytest.approx(0.034)


def test_the_usable_radius_is_the_plate_less_the_cubes_half_diagonal():
    """The condition is "the whole cube is over the plate", so it is the corner that has to fit, not the face."""
    assert plate_usable_radius() == pytest.approx(PLATE_RADIUS - math.sqrt(2.0) * 0.5 * CUBE_SIDE)
    assert plate_usable_radius() == pytest.approx(0.0170, abs=1e-4)
    assert plate_usable_radius() < PLATE_RADIUS - CUBE_HALF_HEIGHT, (
        "a face-inside test would let a third of the cube hang over the rim"
    )


def test_the_scenes_objects_are_in_slot_order_and_the_scene_carries_both():
    """``OBJECT_NAMES`` is the contract; the scene class is where those names become entities."""
    assert OBJECT_NAMES == ("cube", "plate")
    objects = build_objects()
    assert sorted(objects) == sorted(OBJECT_NAMES)
    assert objects["cube"].prim_path.endswith("/Cube")
    assert objects["plate"].prim_path.endswith("/Plate")
    from tasks.cube_plate.assets import CubePlateSceneCfg

    assert CubePlateSceneCfg().objects().keys() == objects.keys()


def test_a_cube_resting_on_the_plate_is_a_success():
    """The shipped placement: on the plate, upright, released, at rest."""
    check = place_on_plate_success(
        SPEC,
        state_on_plate(),
        inside_radius=plate_usable_radius(),
        plate_top=plate_origin_to_top(),
        object_half_height=CUBE_HALF_HEIGHT,
    )
    assert isinstance(check, PlaceCheck)
    assert check.success, check.failed_conditions()
    assert check.failed_conditions() == ()
    assert check.centre_error == pytest.approx(0.0)
    assert check.bottom_error == pytest.approx(0.0)
    assert check.upright_score == pytest.approx(1.0)


def test_a_cube_left_on_the_table_beside_the_plate_is_not():
    """The height test is what separates the two, and it is why the margin has to be under the plate's thickness."""
    on_table = state_on_plate(
        offset=(0.0, 0.0),
        target_pos=(PLATE_ORIGIN[0], PLATE_ORIGIN[1], TABLE_HEIGHT + CUBE_HALF_HEIGHT),
    )
    check = place_on_plate_success(
        SPEC,
        on_table,
        inside_radius=plate_usable_radius(),
        plate_top=plate_origin_to_top(),
        object_half_height=CUBE_HALF_HEIGHT,
    )
    assert not check.success
    assert check.failed_conditions() == ("on_plate",)
    assert check.inside_ok, "a cube on the table directly under the plate's centre is inside the footprint"
    assert check.bottom_error == pytest.approx(PLATE_THICKNESS)
    assert SPEC.height_margin < PLATE_THICKNESS, (
        "the margin must be smaller than the plate's own thickness, or 'on the table' counts as placed"
    )


def test_the_footprint_test_is_the_cubes_corner_not_its_centre():
    """Just inside the usable radius passes; just outside fails, and the measurement says which."""
    inside = place_on_plate_success(
        SPEC,
        state_on_plate(offset=(plate_usable_radius() - 1e-6, 0.0)),
        inside_radius=plate_usable_radius(),
        plate_top=plate_origin_to_top(),
        object_half_height=CUBE_HALF_HEIGHT,
    )
    outside = place_on_plate_success(
        SPEC,
        state_on_plate(offset=(plate_usable_radius() + 1e-3, 0.0)),
        inside_radius=plate_usable_radius(),
        plate_top=plate_origin_to_top(),
        object_half_height=CUBE_HALF_HEIGHT,
    )
    assert inside.inside_ok and inside.success
    assert not outside.inside_ok and not outside.success
    assert outside.failed_conditions() == ("inside",)


def test_the_place_check_names_the_conditions_that_failed():
    """Upright, released and stable are separate conditions with their own measurements."""
    tipped = place_on_plate_success(
        SPEC,
        state_on_plate(target_quat=(math.sin(math.pi / 4), 0.0, 0.0, math.cos(math.pi / 4))),
        inside_radius=plate_usable_radius(),
        plate_top=plate_origin_to_top(),
        object_half_height=CUBE_HALF_HEIGHT,
    )
    assert tipped.failed_conditions() == ("upright",)
    assert tipped.upright_score == pytest.approx(0.0, abs=1e-6)

    held = place_on_plate_success(
        SPEC,
        state_on_plate(gripper_open_ratio=0.10),
        inside_radius=plate_usable_radius(),
        plate_top=plate_origin_to_top(),
        object_half_height=CUBE_HALF_HEIGHT,
    )
    assert held.failed_conditions() == ("gripper_open",)

    moving = place_on_plate_success(
        SPEC,
        state_on_plate(target_lin_vel=(0.4, 0.0, 0.0)),
        inside_radius=plate_usable_radius(),
        plate_top=plate_origin_to_top(),
        object_half_height=CUBE_HALF_HEIGHT,
    )
    assert moving.failed_conditions() == ("stable",)
    assert moving.speed == pytest.approx(0.4)

    record = place_on_plate_success(
        SPEC,
        state_on_plate(offset=(0.05, 0.0), gripper_open_ratio=0.5, target_lin_vel=(0.4, 0.0, 0.0)),
        inside_radius=plate_usable_radius(),
        plate_top=plate_origin_to_top(),
        object_half_height=CUBE_HALF_HEIGHT,
    )
    assert record.failed_conditions() == ("inside", "gripper_open", "stable")
    assert set(record.to_dict()) >= {
        "cube_inside_ok",
        "cube_centre_error",
        "cube_on_plate_ok",
        "cube_bottom_height_error",
        "cube_upright_ok",
        "success_cube_upright_score",
        "gripper_open_ok",
        "gripper_open_percentage",
        "stable_ok",
        "cube_speed",
        "success",
        "failed_conditions",
    }


def test_a_penetrated_cube_fails_the_height_test_rather_than_passing_it():
    """The test is two-sided: a cube pushed *into* the plate is a solver defect, not a placement."""
    into = state_on_plate(target_pos=(PLATE_ORIGIN[0], PLATE_ORIGIN[1], plate_top_height() + CUBE_HALF_HEIGHT - 0.01))
    check = place_on_plate_success(
        SPEC,
        into,
        inside_radius=plate_usable_radius(),
        plate_top=plate_origin_to_top(),
        object_half_height=CUBE_HALF_HEIGHT,
    )
    assert not check.on_plate_ok
    assert check.bottom_error == pytest.approx(0.01)


def test_the_goal_point_is_the_plates_axis_raised_by_the_plate_and_a_half_a_cube():
    """The pure twin of what the controller drives to and the policy is handed."""
    goal = plate_goal_position(PLATE_ORIGIN, side_sign=1.0, lateral_offset=0.0, height_offset=place_z_offset())
    assert goal == pytest.approx((PLATE_ORIGIN[0], PLATE_ORIGIN[1], plate_top_height() + CUBE_HALF_HEIGHT))
    # A task with a lateral goal — a "place it beside" one — is the same expression with a non-zero offset.
    beside = plate_goal_position(PLATE_ORIGIN, side_sign=-1.0, lateral_offset=0.10, height_offset=0.0)
    assert beside == pytest.approx((PLATE_ORIGIN[0], PLATE_ORIGIN[1] - 0.10, PLATE_ORIGIN[2]))


def test_the_sampler_puts_the_cube_at_the_centre_and_the_plate_on_the_drawn_side():
    """Both objects' positions, the side command, and the clamp that keeps the plate out from under the cube."""
    layout, assignment = sample_layout(
        num_envs=64,
        device=torch.device("cpu"),
        placement_side="random",
        cube_noise=0.02,
        plate_noise=0.02,
        plate_offset=PLATE_OFFSET_Y,
        min_plate_offset=0.12,
        generator=torch.Generator().manual_seed(11),
    )
    assert layout.local_xy.shape == (64, 2, 2)
    assert layout.z.tolist() == pytest.approx([TABLE_HEIGHT + CUBE_HALF_HEIGHT, plate_spawn_z()])
    cube = layout.local_xy[:, 0, :]
    plate = layout.local_xy[:, 1, :]
    assert torch.all((cube[:, 0] - CUBE_BASE_XY[0]).abs() <= 0.02 + 1e-6)
    assert torch.all(cube[:, 1].abs() <= 0.02 + 1e-6)
    signs = assignment.side_sign
    assert set(signs.unique().tolist()) == {1.0, -1.0}, "a random side has to draw both"
    assert torch.all(torch.sign(plate[:, 1]) == signs), "the plate's side is the side that was drawn"
    assert torch.all(plate[:, 1].abs() >= 0.12 - 1e-6), "the clamp keeps the plate clear of the cube"
    assert torch.all(plate[:, 1].abs() <= PLATE_OFFSET_Y + 0.02 + 1e-6)
    # ... and the cube is never inside the plate's footprint, so no episode starts already successful.
    gap = torch.linalg.vector_norm(cube - plate, dim=-1)
    assert torch.all(gap > plate_usable_radius() + CUBE_HALF_HEIGHT)


def test_a_fixed_side_is_what_a_fixed_side_means():
    """``left`` and ``right`` are one sign for the whole batch; anything else is refused."""
    for placement_side, expected in (("left", 1.0), ("right", -1.0)):
        assignment = sample_plate_side(
            num_envs=8, device=torch.device("cpu"), placement_side=placement_side
        )
        assert assignment.side_sign.tolist() == [expected] * 8
    with pytest.raises(ValueError, match="placement_side must be"):
        sample_plate_side(num_envs=1, device=torch.device("cpu"), placement_side="sideways")


def test_the_sampler_is_reproducible_from_a_generator():
    """A seed makes a collection reproducible, which is what a dataset's provenance rests on."""
    draws = [
        sample_layout(
            num_envs=4,
            device=torch.device("cpu"),
            placement_side="random",
            cube_noise=0.02,
            plate_noise=0.02,
            generator=torch.Generator().manual_seed(7),
        )
        for _ in range(2)
    ]
    first, second = draws
    assert torch.equal(first[0].local_xy, second[0].local_xy)
    assert torch.equal(first[1].side_sign, second[1].side_sign)
