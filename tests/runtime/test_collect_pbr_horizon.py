"""PBR collection keeps evidence writers without ending the fixed horizon."""

from __future__ import annotations

from types import SimpleNamespace

import torch
import warp as wp

from scripts.collect_setup import _configure_pbr_horizon
from sensetwin.envs.audio_motion.collide import EVIDENCE_FIELDS, collide_success
from sensetwin.runtime.execution import WaveExecution, WaveHooks


def _cfg(success):
    return SimpleNamespace(
        sim=SimpleNamespace(dt=0.01),
        decimation=2,
        episode=SimpleNamespace(length_s=30.0),
        terminations=SimpleNamespace(success=success),
    )


def test_pbr_horizon_keeps_collision_evidence_writer() -> None:
    term = SimpleNamespace(func=collide_success, time_out=False, params={})
    cfg = _cfg(term)
    _configure_pbr_horizon(SimpleNamespace(max_steps=900), cfg)
    wrapped = term.func
    env = _collision_env()
    out = wp.zeros(1, dtype=wp.bool, device="cpu")

    wrapped(env, out)

    assert wrapped.__wrapped__ is collide_success
    assert wrapped._warp_capturable is False
    assert term.params == {}
    assert term.time_out is False
    assert env.collision_evidence[0, 5].item() == 1.0
    assert env._first_success_torch.item() == 1
    assert env._hold_torch.item() == 1
    assert env._step_count_torch.item() == 1
    assert not wp.to_torch(out).any()
    assert cfg.episode.length_s > 900 * cfg.sim.dt * cfg.decimation


class _Scene(dict):
    __getattr__ = dict.__getitem__


def _collision_env():
    poses = torch.tensor([
        [0.3, 0.0, 0.02, 0.0, 0.0, 0.0, 1.0],
        [0.7, 0.0, 0.02, 0.0, 0.0, 0.0, 1.0],
    ]).unsqueeze(0)
    objects = _Scene()
    for index, name in enumerate(("specimen", "support")):
        objects[name] = SimpleNamespace(data=SimpleNamespace(
            root_link_pose_w=SimpleNamespace(torch=poses[:, index]),
            root_com_vel_w=SimpleNamespace(torch=torch.zeros(1, 6)),
        ))
    objects["robot"] = SimpleNamespace(data=SimpleNamespace(
        body_link_pose_w=SimpleNamespace(torch=poses[:, 0]),
    ))
    objects["env_origins"] = torch.zeros(1, 3)
    meter = torch.tensor(
        [1.0, 1.0, 0.1, 0.2, 0.1, 1.0, 0.1, 0.0, 0.0],
    )
    cfg = SimpleNamespace(
        episode=SimpleNamespace(success_hold_steps=lambda _dt: 1),
        sim=SimpleNamespace(dt=0.01),
        decimation=2,
    )
    return SimpleNamespace(
        scene=objects,
        object_names=("specimen", "support"),
        num_envs=1,
        device="cpu",
        invalid=torch.zeros(1, dtype=torch.bool),
        release_tool=SimpleNamespace(
            position=lambda _bodies: torch.tensor([[0.2, 0.0, 0.02]]),
        ),
        initial_receiver=torch.tensor([[0.6, 0.0, 0.02]]),
        robot_contact=SimpleNamespace(read=lambda: torch.zeros(1)),
        collision_meter=SimpleNamespace(read=lambda: meter),
        collision_evidence=torch.zeros(1, len(EVIDENCE_FIELDS)),
        _hold_torch=torch.zeros(1),
        _step_count_torch=torch.zeros(1),
        _first_success_torch=-torch.ones(1),
        cfg=cfg,
    )


def _record_evidence(env, out):
    env.collision_evidence.add_(1.0)
    out.fill_(True)


class _HorizonEnv:
    def __init__(self, cfg):
        self.cfg = cfg
        self.steps = 0
        self.finished = 0
        self.collision_evidence = torch.zeros(1)

    def step(self, _action):
        out = torch.zeros(1, dtype=torch.bool)
        self.cfg.terminations.success.func(self, out)
        self.steps += 1
        self.finished += int(out.any())

    def drain_episodes(self):
        return []


def test_pbr_horizon_runs_full_wave_without_early_episode() -> None:
    cfg = _cfg(SimpleNamespace(func=_record_evidence))
    _configure_pbr_horizon(SimpleNamespace(max_steps=900), cfg)
    env = _HorizonEnv(cfg)

    result = WaveExecution(
        env, max_steps=900, hooks=WaveHooks(action=lambda: None),
    ).run()

    assert result.steps == 900
    assert env.steps == 900
    assert env.finished == 0
    assert env.collision_evidence.item() == 900


def test_pbr_horizon_leaves_missing_success_term_disabled() -> None:
    cfg = _cfg(None)

    _configure_pbr_horizon(SimpleNamespace(max_steps=900), cfg)

    assert cfg.terminations.success is None


def test_non_pbr_collection_keeps_original_success_termination(
    monkeypatch,
) -> None:
    from scripts.collect_setup import _configure_sensors

    def non_collide_success(_env, out):
        out.fill_(True)

    monkeypatch.setattr(
        "scripts.collect_setup._sensor_entries", lambda *_a, **_k: (),
    )
    original = SimpleNamespace(func=non_collide_success, time_out=False)
    cfg = _cfg(original)
    cfg.sensors = SimpleNamespace(
        audio_entries=lambda: (),
        entries=(),
        automatic_contacts=None,
    )

    _configure_sensors(
        SimpleNamespace(audio_renderer="worldsonus"),
        cfg,
        lambda **_kwargs: (),
        pbr=False,
    )

    assert cfg.terminations.success is original
    assert cfg.terminations.success.func is non_collide_success
    assert cfg.episode.length_s == 30.0


def test_pbr_keeps_latched_success_at_truncated_horizon():
    from scripts.collect_wave import CollectWave
    from sensetwin.envs.env import TaskEnv
    from tests.runtime.test_collect_pbr import FakeAudioCapture, _session

    env = _collision_env()
    term = SimpleNamespace(func=collide_success)
    _configure_pbr_horizon(SimpleNamespace(max_steps=30), _cfg(term))
    out = wp.zeros(1, dtype=wp.bool, device="cpu")
    term.func(env, out)
    env.invalid.fill_(True)
    term.func(env, out)
    assert not env._hold_torch.item()
    env.first_success_step_wp = wp.from_torch(env._first_success_torch)
    env._host_values = TaskEnv._host_values
    env.evaluate_rollout = lambda: TaskEnv.evaluate_rollout(env)
    session = _session(FakeAudioCapture(), only_success=True)
    session.env = env
    session.args.audio_renderer = "pbr"
    wave = CollectWave(session, ((0, 0),), 0)
    outcomes = []

    def store(*result):
        outcomes.append(result)
        session.collected_episodes.append(SimpleNamespace(length=30))

    wave._store_episode = store
    wave.finish_open_envs()
    assert session.ep0_success
    assert outcomes == [(0, 0, True, False, True, "max_steps_truncated")]
