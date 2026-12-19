"""Real rigid-push regression for generic contact-pair audio events."""

from __future__ import annotations

from dataclasses import dataclass

import pytest
import torch

from sensetwin.envs.audio_motion.collide import CollideCfg, CollideEnv
from sensetwin.envs.controllers.uniform_push import UniformPushController
from sensetwin.envs.sim2real_bench.audio_contact_samples import (
    ContactAudioObserver,
)

PAIR = ("specimen_support", ("AudioSpecimen",), ("AudioSupport",))
MAX_STEPS = 520
POST_IMPACT_STEPS = 60


@dataclass(frozen=True)
class _Step:
    step: int
    time_s: float
    phase: str
    force_n: float
    events: tuple


def _test_cfg() -> CollideCfg:
    """Keep released physics while omitting unused visual assets."""
    cfg = CollideCfg()
    cfg.scenery = ""
    cfg.sensors.entries = tuple(
        entry for entry in cfg.sensors.entries if entry.kind != "camera"
    )
    cfg.sim.render_interval = cfg.decimation
    return cfg


def _observer(env: CollideEnv) -> ContactAudioObserver:
    return ContactAudioObserver(
        env.sim.physics_manager, [PAIR], num_envs=env.num_envs
    )


def _observe_physics(
    env: CollideEnv,
    controller: UniformPushController,
    rows: list[_Step],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Sample solved forces before the next decimated step replaces them."""
    observer = _observer(env)
    advance = env.sim.step
    dt = float(env.cfg.sim.dt)

    def sample_step(*args, **kwargs):
        observer.capture_pre_step()
        result = advance(*args, **kwargs)
        time_s = (len(rows) + 1) * dt
        observer.sample(time_s)
        events, _activity = observer.drain(0)
        rows.append(_Step(
            step=len(rows) // env.cfg.decimation + 1,
            time_s=time_s,
            phase=controller.phase,
            force_n=float(env.pair_force.read().item()),
            events=tuple(events),
        ))
        return result

    monkeypatch.setattr(env.sim, "step", sample_step)


def _advance_to_impact(
    env: CollideEnv, controller: UniformPushController, rows: list[_Step],
) -> int:
    for step in range(1, MAX_STEPS + 1):
        env.step(controller.act(env))
        assert len(rows) == step * env.cfg.decimation
        if any(row.events for row in rows[-env.cfg.decimation:]):
            return POST_IMPACT_STEPS
    return 0


def _rollout(
    env: CollideEnv, monkeypatch: pytest.MonkeyPatch,
) -> list[_Step]:
    env.reset()
    controller = UniformPushController()
    rows = []
    _observe_physics(env, controller, rows, monkeypatch)
    remaining = _advance_to_impact(env, controller, rows)
    for _ in range(remaining):
        env.step(controller.act(env))
    return rows


def _assert_single_impact(rows: list[_Step]) -> int:
    contacts = [row for row in rows if row.force_n > 0.0]
    events = [event for row in rows for event in row.events]
    assert contacts, "UniformPush never produced specimen-support contact"
    first = contacts[0]
    assert len(events) == 1, (
        f"expected one impact, got {len(events)}; first contact "
        f"step={first.step}, time={first.time_s}, force={first.force_n}, "
        f"phase={first.phase}"
    )
    assert first.phase == "push", (
        f"contact preceded uniform push: {first.phase}"
    )
    event = events[0]
    assert event.kind == "contact_impact"
    assert event.source == "contact"
    assert event.pair_id == PAIR[0]
    physics_dt = rows[1].time_s - rows[0].time_s
    assert abs(event.time_s - contacts[0].time_s) <= physics_dt
    return contacts[0].step


def _assert_no_later_impacts(rows: list[_Step], impact_step: int) -> None:
    later = [event for row in rows if row.step > impact_step
             for event in row.events]
    assert not later, f"contact forces repeated the impact: {later}"


@pytest.mark.gpu
@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA device required"
)
def test_uniform_push_emits_one_impact_without_repeats(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    env = CollideEnv(_test_cfg())
    try:
        rows = _rollout(env, monkeypatch)
        impact_step = _assert_single_impact(rows)
        _assert_no_later_impacts(rows, impact_step)
    finally:
        env.close()
