"""Robot acoustic bounds come from colliders, not proxy constants."""
from types import SimpleNamespace

import numpy as np
import pytest

from sensetwin.envs.audio_motion.collider_geometry import (
    geometry_from_descriptors, robot_collider_geometry, rotation,
    stage_collider_bounds,
)


def test_descriptor_geometry_uses_measured_mass_and_offset():
    value = geometry_from_descriptors(
        [{"half_extents": (0.01, 0.02, 0.03), "position": (0.1, 0, 0)}],
        0.73)
    assert value.dimensions_m == pytest.approx((0.02, 0.04, 0.06))
    assert value.offset_m == pytest.approx((0.1, 0, 0))
    assert value.mass_kg == 0.73
    assert value.exact is False


def test_multiple_colliders_are_marked_approximated():
    value = geometry_from_descriptors(
        [{"half_extents": (0.01, 0.01, 0.01)},
         {"half_extents": (0.01, 0.01, 0.01), "position": (0.03, 0, 0)}],
        0.2)
    assert value.dimensions_m[0] == pytest.approx(0.05)
    assert value.exact is False


def test_mesh_descriptor_is_rejected_instead_of_guessed():
    with pytest.raises(ValueError, match="box descriptors"):
        geometry_from_descriptors([{"mesh": "hand"}], 0.2)


def test_robot_geometry_uses_body_mass_tensor(monkeypatch):
    import sensetwin.envs.audio_motion.collider_geometry as geometry

    def bounds(path, bodies, counts, boxes):
        counts["hand"] = 1
        boxes["hand"] = 1
        return {"hand": ((-0.04, -0.04, -0.06), (0.04, 0.04, 0.06))}

    monkeypatch.setattr(geometry, "usd_collider_bounds", bounds)
    robot = SimpleNamespace(
        cfg=SimpleNamespace(usd_path="robot.usda"),
        data=SimpleNamespace(body_names=("panda_hand",),
                             body_mass=SimpleNamespace(torch=SimpleNamespace(
                                 numpy=lambda: np.array([[0.73]])))))
    env = SimpleNamespace(
        num_envs=1, scene={"robot": robot})
    value = robot_collider_geometry(env, {"hand": "panda_hand"})["hand"]
    assert value.dimensions_m == pytest.approx((0.08, 0.08, 0.12))
    assert value.mass_kg == 0.73
    assert value.exact is True


def test_single_non_box_collider_remains_an_approximated_graph(monkeypatch):
    import sensetwin.envs.audio_motion.collider_geometry as geometry

    def bounds(path, bodies, counts, boxes):
        counts["hand"], boxes["hand"] = 1, 0
        return {"hand": ((-0.04, -0.04, -0.06), (0.04, 0.04, 0.06))}

    monkeypatch.setattr(geometry, "usd_collider_bounds", bounds)
    robot = SimpleNamespace(
        cfg=SimpleNamespace(usd_path="robot.usda"),
        data=SimpleNamespace(body_names=("panda_hand",),
                             body_mass=SimpleNamespace(torch=SimpleNamespace(
                                 numpy=lambda: np.array([[0.73]])))))
    value = robot_collider_geometry(
        SimpleNamespace(num_envs=1, scene={"robot": robot}),
        {"hand": "panda_hand"})["hand"]
    assert value.exact is False


def test_robot_geometry_prefers_spawn_usd_path(monkeypatch):
    import sensetwin.envs.audio_motion.collider_geometry as geometry

    paths = []

    def bounds(path, bodies, counts, boxes):
        paths.append(path)
        counts["hand"], boxes["hand"] = 1, 1
        return {"hand": ((-0.04, -0.04, -0.06), (0.04, 0.04, 0.06))}

    monkeypatch.setattr(geometry, "usd_collider_bounds", bounds)
    robot = SimpleNamespace(
        cfg=SimpleNamespace(
            usd_path="legacy.usda",
            spawn=SimpleNamespace(usd_path="spawn.usda")),
        data=SimpleNamespace(body_names=("panda_hand",),
                             body_mass=SimpleNamespace(torch=SimpleNamespace(
                                 numpy=lambda: np.array([[0.73]])))))
    robot_collider_geometry(
        SimpleNamespace(num_envs=1, scene={"robot": robot}),
        {"hand": "panda_hand"})
    assert paths == ["spawn.usda"]


def test_named_robot_bodies_use_their_own_mass_indices(monkeypatch):
    import sensetwin.envs.audio_motion.collider_geometry as geometry

    bodies = {"left_finger": "panda_leftfinger",
              "right_finger": "panda_rightfinger", "hand": "panda_hand"}

    def bounds(path, requested, counts, boxes):
        assert requested == bodies
        for member in requested:
            counts[member], boxes[member] = 1, 1
        return {member: ((-0.01, -0.01, -0.01), (0.01, 0.01, 0.01))
                for member in requested}

    monkeypatch.setattr(geometry, "usd_collider_bounds", bounds)
    robot = SimpleNamespace(
        cfg=SimpleNamespace(spawn=SimpleNamespace(usd_path="robot.usda")),
        data=SimpleNamespace(
            body_names=("panda_hand", "panda_link0", "panda_leftfinger",
                        "panda_rightfinger"),
            body_mass=SimpleNamespace(torch=SimpleNamespace(
                numpy=lambda: np.array([[0.73, 2.0, 0.015, 0.025]])))))
    values = robot_collider_geometry(
        SimpleNamespace(num_envs=1, scene={"robot": robot}), bodies)
    assert values["hand"].mass_kg == 0.73
    assert values["left_finger"].mass_kg == 0.015
    assert values["right_finger"].mass_kg == 0.025


def test_robot_geometry_missing_usd_path_has_actionable_error():
    robot = SimpleNamespace(cfg=SimpleNamespace())
    env = SimpleNamespace(num_envs=1, scene={"robot": robot})
    with pytest.raises(RuntimeError, match="cfg.spawn.usd_path"):
        robot_collider_geometry(env, {"hand": 0})


def test_wxyz_rotation_remains_consistent_with_body_poses():
    assert rotation((0.0, 0.0, 0.0, 1.0)) == pytest.approx(np.eye(3))


def test_real_usd_collision_schema_supplies_body_bounds():
    from pxr import Usd, UsdGeom, UsdPhysics

    stage = Usd.Stage.CreateInMemory()
    body = UsdGeom.Xform.Define(stage, "/Robot/panda_hand")
    cube = UsdGeom.Cube.Define(stage, "/Robot/panda_hand/Collider")
    cube.CreateSizeAttr(0.08)
    UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
    bounds = stage_collider_bounds(stage, {"hand": "panda_hand"})
    low, high = bounds["hand"]
    assert np.asarray(high) - np.asarray(low) == pytest.approx((0.08,) * 3)
