"""Object pose reads must select the episode's world in a batched scene."""

from types import SimpleNamespace

import pytest
import torch

from sensetwin.envs.sim2real_bench.benchmark_state import BenchTaskContext
from sensetwin.envs.sim2real_bench.tac_02_automotive_connector import (
    task_tac_02_automotive_connector,
)
from sensetwin.envs.sim2real_bench.task_kit import obj_pos, obj_quat_xyzw


def _scene():
    poses = torch.tensor([
        [1., 2., 3., 0., 0., 0., 1.],
        [11., 4., 5., 1., 0., 0., 0.],
    ])
    data = SimpleNamespace(root_link_pose_w=SimpleNamespace(torch=poses))
    return {"jar": SimpleNamespace(data=data)}


def test_reads_world_position_and_orientation_for_selected_row():
    scene = _scene()
    ctx = BenchTaskContext(scene=scene, env_id=1)
    point = obj_pos(ctx, "jar")
    assert point.tolist() == [11., 4., 5.]
    assert obj_quat_xyzw(ctx, "jar").tolist() == [1., 0., 0., 0.]
    point[2] += 1.
    assert obj_pos(ctx, "jar")[2] == 5.


def test_single_world_context_without_index_reads_first_pose():
    ctx = SimpleNamespace(scene=_scene())
    assert obj_pos(ctx, "jar").tolist() == [1., 2., 3.]
    assert obj_quat_xyzw(ctx, "jar").tolist() == [0., 0., 0., 1.]


def _connector_body(height):
    poses = torch.tensor([
        [0., 0., 0., 0., 0., 0., 1.],
        [2.5, -2.5, height, 0., 0., 1., 0.],
    ])
    data = SimpleNamespace(root_link_pose_w=SimpleNamespace(torch=poses))
    return SimpleNamespace(data=data)


def test_connector_uses_current_world_poses_for_each_check():
    scene = {
        "plug": _connector_body(0.029),
        "deck": _connector_body(0.0),
        "guide": _connector_body(0.0),
    }
    ctx = BenchTaskContext(
        scene=scene,
        env_id=1,
        ep_spec=SimpleNamespace(params={}),
        source_table_load=0.11,
        release_frames=8,
        depth_before_release=0.016,
    )
    check = task_tac_02_automotive_connector().check_success
    success, metrics = check(ctx)
    assert success
    assert metrics["depth_mm"] == pytest.approx(16)
    assert metrics["blade_inside"]

    scene["guide"].data.root_link_pose_w.torch[1, 0] += 0.002
    success, metrics = check(ctx)
    assert not success
    assert metrics["right_station_error_mm"] == pytest.approx(2, abs=0.001)

    ctx.env_id = 0
    success, metrics = check(ctx)
    assert not success
    assert metrics["depth_mm"] == pytest.approx(45)
