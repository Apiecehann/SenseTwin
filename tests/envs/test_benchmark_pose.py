"""Object pose reads must select the episode's world in a batched scene."""

from types import SimpleNamespace

import torch

from sensetwin.envs.sim2real_bench.benchmark_state import BenchTaskContext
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
