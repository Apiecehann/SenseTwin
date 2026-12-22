"""Batch scoring shares one readback without changing success records."""

from types import SimpleNamespace as NS

import pytest
import torch

from sensetwin.envs.sim2real_bench import score_3d_view, task_pose
from sensetwin.envs.sim2real_bench.score_3d_single import Stack
from sensetwin.envs.sim2real_bench.benchmark_env import BenchmarkEnv
from sensetwin.envs.sim2real_bench.benchmark_state import (
    BenchTaskContext,
    EpisodeState,
)
from sensetwin.envs.sim2real_bench.sim26_tasks_3d_single import (
    task_3d_01_stack_blocks_three,
)
from sensetwin.envs.sim2real_bench.tac_02_automotive_connector import (
    DECK,
    task_tac_02_automotive_connector,
)


class _Scene(dict):
    def __init__(self, heights, count, device):
        super().__init__()
        self.benchmark_entity_names = tuple(heights)
        self.env_origins = torch.zeros(count, 3, device=device)
        self.env_origins[:, 0] = torch.arange(count, device=device) * 2.5
        for name, z in heights.items():
            poses = torch.zeros(count, 7, device=device)
            poses[:, :3] = self.env_origins
            poses[:, 2] += z
            poses[:, 6] = 1
            self[name] = NS(data=NS(root_link_pose_w=NS(torch=poses)))


def _stack():
    heights = dict(block_base=0, block_mid=0.04, block_top=0.08)
    return task_3d_01_stack_blocks_three(), heights


def _connector():
    heights = dict(base=0, plug=DECK - 0.016, guide=0, deck=0)
    return task_tac_02_automotive_connector(), heights


def _env(factory, count=4, device="cpu"):
    env = BenchmarkEnv.__new__(BenchmarkEnv)
    env.task, heights = factory()
    env.scene = _Scene(heights, count, device)
    env._episodes = []
    for i in range(count):
        ctx = BenchTaskContext(
            scene=env.scene, env_id=i, ep_spec=NS(params={}),
            release_gaps=[0.001, 0.002], source_table_load=0.2,
            release_frames=8, depth_before_release=0.016,
        )
        env._episodes.append(EpisodeState(ctx.ep_spec, ctx))
    return env


@pytest.mark.parametrize("factory", [_stack, _connector])
def test_batch_matches_live_predicates(factory, monkeypatch):
    env = _env(factory)
    if factory is _stack:
        for state in env._episodes:
            ctx = state.context
            ctx.task = env.task
            ctx._tracker = Stack()
            ctx._tracker.release_gaps = ctx.release_gaps
    env._episodes[1].active = False
    last = env.scene.benchmark_entity_names[-1]
    poses = env.scene[last].data.root_link_pose_w.torch
    poses[2, 0] += 0.1
    expected = [env.check_episode(i) for i in range(4)]
    assert [ok for ok, _ in expected] == [True, True, False, True]
    reads = []
    cpu = torch.Tensor.cpu

    def record(tensor):
        reads.append(tensor.shape)
        return cpu(tensor)

    monkeypatch.setattr(torch.Tensor, "cpu", record)
    env._finish_successes()
    assert reads == [(len(env.scene), 4, 7)]
    events = env.drain_episodes()
    assert [e["env_id"] for e in events] == [0, 3]
    assert [e["metrics"] for e in events] == [expected[i][1] for i in (0, 3)]
    assert env._episodes[1].steps == 0
    poses[2, 0] = env.scene.env_origins[2, 0]
    env._finish_successes()
    event, = env.drain_episodes()
    assert event["env_id"] == 2
    assert event["first_success_step"] == 1
    assert event["total_return"] == 0
    env._finish_successes()
    assert len(reads) == 2


def test_scoring_failure_releases_snapshot_and_scripted_reads_stay_live():
    env = _env(_stack)
    ctx = env.context(2)
    name = "block_base"
    with pytest.raises(RuntimeError), task_pose.scoring_poses():
        point = task_pose.obj_pos(ctx, name)
        assert point[0] == 0
        ctx.scripted = True
        assert task_pose.obj_pos(ctx, name)[0] == 5
        ctx.scripted = False
        env.scene[name].data.root_link_pose_w.torch[2, 0] += 1
        raise RuntimeError("predicate failed")
    assert task_pose.obj_pos(ctx, name)[0] == 1

def _tracker(data):
    tracker = Stack()
    tracker.names = ["A", "B", "C"]
    tracker.data = data
    tracker.count = data.nacon
    tracker.world = torch.tensor([0, 1, 1, 0], dtype=torch.int32)
    tracker.geom = torch.tensor(
        [[0, 1], [1, 2], [0, 1], [0, 2]], dtype=torch.int32,
    )
    tracker.dist = torch.tensor([0.0002, -0.1, 0.00021, 0.])
    return tracker


def test_shared_contact_substeps(monkeypatch):
    data = NS(nacon=torch.tensor([3], dtype=torch.int32), naconmax=4)
    a, b = _tracker(data), _tracker(data)
    reads = []
    read = score_3d_view._read_contacts

    def record(tracker):
        reads.append(tracker)
        return read(tracker)

    monkeypatch.setattr(score_3d_view, "_read_contacts", record)
    with score_3d_view.contact_frame():
        a.contact(NS(env_id=0), 0.)
        b.contact(NS(env_id=1), 0.)
    assert reads == [a]
    assert a.pairs == {("A", "B"), ("B", "A")}
    assert b.pairs == {("B", "C"), ("C", "B")}
    data.nacon.fill_(0)
    with score_3d_view.contact_frame():
        b.contact(NS(env_id=1), 1.)
    assert reads == [a, b]
    assert b.touch("C", "B")
    data.nacon.fill_(4)
    with pytest.raises(RuntimeError, match="buffer exhausted"):
        with score_3d_view.contact_frame():
            b.contact(NS(env_id=1), 2.)


def test_solver_and_force_read(monkeypatch):
    from sensetwin.envs.sim2real_bench.benchmark_sampling import (
        _SamplingMixin,
    )

    data = NS(nacon=torch.tensor([3], dtype=torch.int32), naconmax=4)
    env = _SamplingMixin()
    env.cfg = NS(sim=NS(dt=.01))
    env._columns = (("pair",), ("pad",))
    env._batch_peaks = torch.tensor([[1., 2.], [3., 4.]])
    env._invalid_contact = torch.zeros(1)
    a, b = _tracker(data), _tracker(data)
    contexts = [
        NS(env_id=i, _tracker=t, pair_forces={}, on_contact_substep=None,
           collision_gate=None, time_s=0.)
        for i, t in enumerate((a, b))
    ]
    env._episodes = [NS(active=True, context=c) for c in contexts]
    monkeypatch.setattr(score_3d_view, "_read_contacts", pytest.fail)
    seen = []
    contexts[0].on_contact_substep = lambda c, t: seen.append((
        c.pair_forces["pair"], c._tracker.touch("A", "B")
    ))
    env._contact_callbacks(0)
    assert b.touch("C", "B")
    assert contexts[1].pair_forces == {"pair": 3.}
    data.nacon.zero_()
    env._contact_callbacks(1)
    assert seen == [(1., True), (1., True)]
    data.nacon.fill_(4)
    env._invalid_contact.fill_(1)
    with pytest.raises(IndexError, match="world out of range"):
        env._contact_callbacks(2)
    env._invalid_contact.zero_()
    with pytest.raises(RuntimeError, match="buffer exhausted"):
        env._contact_callbacks(2)
    assert len(seen) == 2
