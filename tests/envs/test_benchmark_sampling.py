"""Exercise Bench lifecycle sampling against controlled substep loads."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import warp as wp

from sensetwin.envs.sim2real_bench.benchmark_lifecycle import (
    _LifecycleMixin,
)
from sensetwin.envs.sim2real_bench.benchmark_state import EpisodeState
from sensetwin.sim.backends import newton_pair_batch as backend
from sensetwin.sim.backends.newton_pair_force import PairNormalForce


def _env(pairs, pads, enabled=True, device="cpu"):
    env = _LifecycleMixin()
    env.num_envs = 2
    env.device = device
    env.sim = Mock()
    env.scene = Mock()
    env.servo = Mock()
    env.task = SimpleNamespace(sample_episode=None)
    env.variant_id = 0
    env.cfg = SimpleNamespace(
        benchmark_batch_normal_forces=enabled,
        decimation=3,
        sim=SimpleNamespace(dt=0.125),
    )
    env.pair_monitors = pairs
    env.pad_monitors = pads
    env._last_pair_forces = {n: torch.zeros(2, device=device) for n in pairs}
    env._last_pad_forces = {n: torch.zeros(2, device=device) for n in pads}
    env._episodes = [EpisodeState(*env._episode_state(i)) for i in range(2)]
    return env


def _contacts(device, load):
    def array(data, dtype):
        return wp.array(data, dtype=dtype, device=device)

    return SimpleNamespace(
        rigid_contact_count=array([4], wp.int32),
        rigid_contact_max=4,
        rigid_contact_shape0=array([0, 2, 4, 5], wp.int32),
        rigid_contact_shape1=array([1, 3, 1, 3], wp.int32),
        rigid_contact_normal=array([(0, 0, 1)] * 4, wp.vec3),
        force=array(
            [(0, 0, z, 0, 0, 0) for z in (load, 4, 8 - load, load)],
            wp.spatial_vector,
        ),
    )


def _native(device, enabled):
    labels = [
        "/env_0/tip", "/env_0/box", "/env_1/tip", "/env_1/box",
        "/env_0/pad", "/env_1/pad",
    ]
    manager = Mock()
    manager.get_model.return_value = SimpleNamespace(shape_label=labels)
    pair = PairNormalForce(manager, ["tip"], ["box"], 2, device)
    pad = PairNormalForce(manager, ["pad"], ["box"], 2, device)
    env = _env({"hit": pair}, {"finger": pad}, enabled, device)
    samples = [_contacts(device, x) for x in (2, 5, 1)]
    env.scene.update.side_effect = lambda dt: setattr(
        manager.get_contacts, "return_value", samples.pop(0)
    )
    return env


def _observe(ctx, log):
    i = ctx.env_id
    ctx.collision_gate = SimpleNamespace(
        contacts=lambda step: log.append(("contacts", i)),
        sample=lambda step, phase: log.append(("sample", i)),
    )

    def contact(c, time):
        load = c.pair_forces["hit"]
        log.append(("contact", i, time, load, c.max_finger_force))
        if load >= 5 and not c.custom_events:
            c.emit(load, "tap")

    def post(c):
        score = int(c.pair_forces["hit"] >= 5)
        log.append(("post", i, score, c.max_finger_force))

    ctx.on_contact_substep = contact
    ctx.on_post_physics = post


_DEVICES = pytest.mark.parametrize("device", [
    "cpu",
    pytest.param("cuda:0", marks=pytest.mark.skipif(
        not torch.cuda.is_available(), reason="CUDA unavailable"
    )),
])


@_DEVICES
@pytest.mark.parametrize("enabled", [True, False])
def test_substep_contract(device, enabled, monkeypatch):
    if device == "cpu":
        # Exercise the native batch kernel on CPU-only CI too.
        monkeypatch.setattr(backend, "can_batch", backend._shared_layout)
    env = _native(device, enabled)
    log = []
    for state in env._episodes:
        _observe(state.context, log)
    result = env.advance()
    _verify_step(env, log, result, enabled)


def _verify_step(env, log, result, enabled):
    manager = env.pair_monitors["hit"].manager
    assert manager.get_contacts.call_count == (3 if enabled else 6)
    expected = []
    for sub, peak in enumerate((2, 5, 5), 1):
        t = 0.125 * sub
        expected.extend([
            ("contacts", 0), ("contact", 0, t, peak, 0),
            ("contacts", 1), ("contact", 1, t, 4, 0),
        ])
    assert log == expected + [
        ("sample", 0), ("post", 0, 1, 7),
        ("sample", 1), ("post", 1, 0, 5),
    ]
    assert env._episodes[0].context.custom_events == [(0, 5, "tap")]
    assert env._episodes[1].context.custom_events == []
    assert result["pair_forces"]["hit"].tolist() == [5, 4]
    assert result["pad_forces"]["finger"].tolist() == [7, 5]
    assert env.contact_force_per_env().tolist() == [7, 5]


def test_replace_during_callback(monkeypatch):
    monkeypatch.setattr(backend, "can_batch", backend._shared_layout)
    env = _native("cpu", True)
    ctx = env._episodes[0].context
    original = ctx.pair_monitors["hit"]
    custom = Mock()
    custom.read.return_value = torch.tensor([6.0, -1.0])
    paths = []

    def swap(c, time):
        paths.append(env._force_binding.path)
        c.pair_monitors["hit"] = custom if time == 0.125 else original

    ctx.on_contact_substep = swap
    env.advance()
    assert paths == ["batch", "individual", "batch"]
    custom.read.assert_called_once_with()
    assert ctx.pair_forces == {"hit": 6}
    assert env._episodes[1].context.pair_forces == {"hit": 4}
    assert env._episodes[1].context.max_finger_force == 5


def test_empty_settle_partial_reset():
    env = _env({}, {})
    env.advance()
    assert env.contact_forces() == {"pair": {}, "pad": {}}
    assert env._episodes[0].context.max_finger_force == 0
    env.pair_monitors["new"] = Mock()
    env.settle()
    env.pair_monitors["new"].read.assert_not_called()
    env._write_reset = Mock()
    env._reset_sensors = Mock()
    first, second = env._episodes
    env.reset(env_ids=[1])
    assert env._episodes[0] is first
    assert env._episodes[1] is not second
    assert env._episodes[1].context.pair_forces == {"new": 0}


@pytest.fixture
def transfers(monkeypatch):
    shapes = []
    tolist = torch.Tensor.tolist

    def record(tensor):
        shapes.append(tensor.shape)
        return tolist(tensor)

    monkeypatch.setattr(torch.Tensor, "tolist", record)
    return shapes


def test_shared_callback_reads(monkeypatch, transfers):
    env = _native("cpu", True)
    monkeypatch.setattr(backend, "can_batch", backend._shared_layout)
    for state in env._episodes:
        state.context.on_contact_substep = Mock()
    env.advance()
    assert transfers == [(2, 2)] * 3 + [(2, 3)]


@_DEVICES
@pytest.mark.parametrize("mode,steps,reads", [
    ("callback", 1, 1), ("end", 3, 1), ("rebind", 3, 1), ("disable", 3, 0)
])
def test_invalid_sample_aborts_step(
    monkeypatch, transfers, device, mode, steps, reads
):
    monkeypatch.setattr(backend, "can_batch", backend._shared_layout)
    env = _native(device, True)
    ctx = env._episodes[0].context
    callback = Mock()
    if mode == "callback":
        ctx.on_contact_substep = callback
    ctx.on_post_physics = Mock()
    update = env.scene.update.side_effect

    def corrupt_first(dt):
        update(dt)
        _change_sample(env, mode)

    env.scene.update.side_effect = corrupt_first
    with pytest.raises(IndexError, match="shape"):
        env.advance()
    callback.assert_not_called()
    ctx.on_post_physics.assert_not_called()
    assert env.scene.update.call_count == steps
    assert len(transfers) == reads


def _change_sample(env, mode):
    pair = env.pair_monitors["hit"]
    if env.scene.update.call_count == 1:
        contacts = pair.manager.get_contacts.return_value
        wp.to_torch(contacts.rigid_contact_shape0)[0] = 6
        return
    env.cfg.benchmark_batch_normal_forces = mode != "disable"
    if mode == "rebind":
        pair.first = pair.first.clone()


def test_reused_sample_and_host_reads(transfers):
    env = _env({}, {"pad": Mock()})
    sample = torch.tensor([[float("nan")], [float("inf")]])
    batch = Mock(spec=backend.PairNormalForceBatch)
    batch.read_deferred.return_value = sample
    env._force_binding.select = Mock(return_value=batch)
    old = env.advance()["pad_forces"]["pad"]
    sample.fill_(-1)
    env.advance()
    assert transfers == [(2, 2), (2, 2)]
    assert sample.eq(-1).all()
    assert old.tolist() == [0, torch.finfo(torch.float32).max]
    assert env._episodes[1].context.max_finger_force == 0


@pytest.mark.parametrize("group", ["pair", "pad"])
def test_remove_during_callback(monkeypatch, group):
    monkeypatch.setattr(backend, "can_batch", backend._shared_layout)
    env = _native("cpu", True)
    del env.cfg.benchmark_batch_normal_forces
    ctx = env._episodes[0].context
    paths = []

    def remove(c, time):
        paths.append(env._force_binding.path)
        if time == 0.125:
            getattr(env, f"{group}_monitors").clear()

    ctx.on_contact_substep = remove
    env.advance()
    assert paths == ["batch", "individual", "individual"]
    assert ctx.pair_forces == {"hit": 2 if group == "pair" else 5}
    assert ctx.pad_forces == {"finger": 6 if group == "pad" else 7}
    assert ctx.max_finger_force == ctx.pad_forces["finger"]


def test_reorder_during_callback(monkeypatch):
    monkeypatch.setattr(backend, "can_batch", backend._shared_layout)
    env = _native("cpu", True)
    env.pair_monitors["other"] = env.pad_monitors["finger"]
    env._last_pair_forces["other"] = torch.zeros(2)
    ctx = env._episodes[0].context
    samples = []

    def reorder(c, time):
        assert env._force_binding.path == "batch"
        samples.append(c.pair_forces.copy())
        c.pair_monitors["hit"] = c.pair_monitors.pop("hit")

    ctx.on_contact_substep = reorder
    env.advance()
    assert samples == [
        {"hit": 2, "other": 6},
        {"hit": 5, "other": 6},
        {"hit": 5, "other": 7},
    ]
    assert ctx.pair_forces == samples[-1]
