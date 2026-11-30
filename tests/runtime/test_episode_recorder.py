"""The environment side of the recording seam: which bodies it finds, and what it reads off them.

The poses themselves are read off a real scene in ``tests/integration``; what is worth pinning here is the *discovery*,
because it is the one place this repository deliberately discovers rather than declares, and the failure it guards
against is a body missing from a recording — which draws a scene that is not the one that was recorded.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import torch

from runtime.record import SCENE_FAMILIES, body_pose, scene_body_names


class _Scene:
    """A scene-shaped object: the two dictionaries discovery reads, and the subscripting a body is fetched by."""

    def __init__(self, *, articulations=(), rigid_objects=()) -> None:
        self.articulations = dict(articulations)
        self.rigid_objects = dict(rigid_objects)
        self._bodies = {**self.articulations, **self.rigid_objects}

    def __getitem__(self, name: str) -> object:
        return self._bodies[name]


def _env(*, articulations=(), rigid_objects=(), scene: bool = True) -> SimpleNamespace:
    """An environment-shaped object with just enough of a scene to be asked which bodies it holds."""
    return SimpleNamespace(scene=_Scene(articulations=articulations, rigid_objects=rigid_objects)) if scene else SimpleNamespace()


def test_the_robot_comes_first_and_then_the_rigid_objects():
    """The order the poses are written in is the order a reader addresses them by name, so it has to be stated."""
    env = _env(articulations=[("robot", object())], rigid_objects=[("Cup_red", object()), ("table", object())])
    assert scene_body_names(env) == ("robot", "Cup_red", "table")
    assert SCENE_FAMILIES == ("articulations", "rigid_objects")


def test_an_environment_with_no_scene_holds_no_bodies():
    """A fake, or an environment whose scene was never built: nothing to record is the honest answer, not an error."""
    assert scene_body_names(SimpleNamespace()) == ()
    assert scene_body_names(_env(scene=False)) == ()


def test_an_environment_whose_scene_is_empty_holds_no_bodies():
    assert scene_body_names(_env()) == ()


def test_every_body_name_is_a_string():
    """Names become entity paths, so a non-string key would be a path built out of an object's ``repr``."""
    env = _env(rigid_objects=[(7, object())])
    assert scene_body_names(env) == ("7",)
    assert all(isinstance(name, str) for name in scene_body_names(env))


def test_a_pose_is_the_body_s_root_link_on_the_host_as_float32():
    """A body's placement is its root link pose; its links follow from the joint positions recorded beside it.

    Read on the host and widened to float32 here rather than in the recorder, because a recording's reader is numpy:
    the device the physics runs on is not an axis of what a recording holds.
    """
    poses = torch.arange(2 * 7, dtype=torch.float32).reshape(2, 7)
    asset = SimpleNamespace(data=SimpleNamespace(root_link_pose_w=SimpleNamespace(torch=poses)))
    env = _env(rigid_objects=[("table", asset)])

    pose = body_pose(env, "table")
    np.testing.assert_array_equal(pose, poses.numpy())
    assert pose.shape == (2, 7)
    assert pose.dtype == np.float32
